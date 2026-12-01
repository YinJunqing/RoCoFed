import copy
import logging
import math
import time
from itertools import islice, zip_longest

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader

from attacks.adversary import Adversary
from roles.role_utils import calculate_update, flatten_param


def _forward_with_features(model, images):
    # TE-AGG measures the input of the final linear classifier.
    head = next(layer for layer in reversed(list(model.modules())) if isinstance(layer, nn.Linear))
    features = None

    def capture_features(_module, inputs):
        nonlocal features
        features = inputs[0].flatten(1)

    handle = head.register_forward_pre_hook(capture_features)
    try:
        logits = model(images)
    finally:
        handle.remove()
    return logits, features


def _balanced_proxy_batch(groups, size, generator):
    order = torch.randperm(len(groups), generator=generator)[:size].tolist()
    shuffled = [groups[i][torch.randperm(len(groups[i]), generator=generator)[:size]].tolist()
                for i in order]
    interleaved = (index for row in zip_longest(*shuffled) for index in row if index is not None)
    return torch.tensor(list(islice(interleaved, size)), dtype=torch.long)


def _trust_losses(logits, features, ref_log_probs, ref_features, labels):
    data_loss = F.cross_entropy(logits, labels)
    classes, group_ids, counts = torch.unique(labels, return_inverse=True, return_counts=True)
    centroid_deltas = features.new_zeros((len(classes), features.size(1)))
    centroid_deltas = centroid_deltas.index_add(0, group_ids, features - ref_features)
    feature_loss = (centroid_deltas / counts.unsqueeze(1)).norm(dim=1).mean()
    log_probs = F.log_softmax(logits, dim=1)
    behavior_loss = (log_probs.exp() * (log_probs - ref_log_probs)).sum(dim=1).mean()
    return data_loss, feature_loss, behavior_loss


def _diagnostic_l2(tensors):
    """Float64 scalar accumulation avoids overflowing squared finite gradients."""
    values = [tensor.detach().to(torch.float64).square().sum() for tensor in tensors]
    return torch.stack(values).sum().sqrt().item() if values else 0.0


class TAMPAdversary(Adversary):
    """Perturb one clean local model using only client data and its broadcast model."""

    def __init__(self, adversary_list, config):
        super().__init__(adversary_list)
        self.steps = config.tamp_steps
        self.real_batch_size = config.tamp_real_batch_size
        self.proxy_batch_size = config.tamp_proxy_batch_size
        self.weights = (config.tamp_lambda_data, config.tamp_lambda_feature,
                        config.tamp_lambda_behavior)
        self.lr = config.tamp_lr
        self.step_budget_ratio = getattr(config, 'tamp_step_budget_ratio', None)
        if self.steps < 0 or min(self.real_batch_size, self.proxy_batch_size) < 1:
            raise ValueError('TAMP requires nonnegative steps and positive batch sizes.')
        if any(not math.isfinite(weight) or weight < 0 for weight in self.weights):
            raise ValueError('TAMP loss weights must be finite and nonnegative.')
        if self.lr is not None and (not math.isfinite(self.lr) or self.lr < 0):
            raise ValueError('TAMP learning rate must be finite and nonnegative.')
        if self.step_budget_ratio is not None and (
                not math.isfinite(self.step_budget_ratio) or self.step_budget_ratio <= 0):
            raise ValueError('TAMP step budget ratio must be finite and positive, or None.')

    def poison(self, w_base, w_clean, local_data, proxy_condensed, *, local_lr,
               seed, client_id, round_number, num_classes):
        context = f'TAMP round={round_number} client={client_id}'
        device = next(w_clean.parameters()).device
        if device.type == 'cuda':
            torch.cuda.synchronize(device)
        start = time.perf_counter()
        clean_update = flatten_param(calculate_update(w_clean, w_base)).detach()
        clean_norm = clean_update.norm().item()
        if not math.isfinite(clean_norm):
            logging.error('%s clean update norm is non-finite: %s', context, clean_norm)
            raise FloatingPointError(f'{context} has a non-finite clean update norm.')
        has_proxy = proxy_condensed is not None and len(proxy_condensed[1]) > 0
        if self.steps == 0 or clean_norm == 0 or not len(local_data) or not has_proxy:
            logging.warning('%s skipped. steps=0 configured_steps=%s clean_norm=%.6g '
                            'real_samples=%s has_proxy=%s', context, self.steps, clean_norm,
                            len(local_data), has_proxy)
            return clean_update

        clean_parameter_norm = _diagnostic_l2(
            clean.detach() - base.detach()
            for clean, base in zip(w_clean.parameters(), w_base.parameters())
        )
        logging.info('%s clean_upload_norm=%.6g clean_parameter_norm=%.6g step_budget_ratio=%s',
                     context, clean_norm, clean_parameter_norm, self.step_budget_ratio)
        if self.step_budget_ratio is not None and clean_parameter_norm == 0:
            logging.warning('%s skipped. steps=0 reason=zero_clean_parameter_radius', context)
            return clean_update

        proxy_images, proxy_labels = proxy_condensed
        groups = [(proxy_labels == label).nonzero(as_tuple=True)[0] for label in proxy_labels.unique()]
        generator = torch.Generator().manual_seed(seed)
        batches = [_balanced_proxy_batch(groups, self.proxy_batch_size, generator)
                   for _ in range(self.steps)]
        reference_ids = torch.cat(batches).unique()
        lr = local_lr if self.lr is None else self.lr
        logging.info('%s reference=broadcast_global optimizer=SGD lr=%.6g '
                     'proxy_samples=%s proxy_classes=%s/%s reference_samples=%s',
                     context, lr, len(proxy_labels), len(groups), num_classes, len(reference_ids))

        reference_start = time.perf_counter()
        reference = copy.deepcopy(w_base).eval().requires_grad_(False)
        ref_features, ref_log_probs = [], []
        with torch.no_grad():
            for indices in reference_ids.split(self.proxy_batch_size):
                logits, features = _forward_with_features(reference, proxy_images[indices].to(device))
                ref_features.append(features)
                ref_log_probs.append(F.log_softmax(logits, dim=1))
        ref_features = torch.cat(ref_features)
        ref_log_probs = torch.cat(ref_log_probs)
        del reference
        if device.type == 'cuda':
            torch.cuda.synchronize(device)
        reference_ms = (time.perf_counter() - reference_start) * 1000

        model = copy.deepcopy(w_clean).eval()
        optimizer = torch.optim.SGD(model.parameters(), lr=lr)
        real_loader = DataLoader(local_data, batch_size=self.real_batch_size,
                                 shuffle=True, generator=generator)
        real_batches = iter(real_loader)
        loss_weights = ref_log_probs.new_tensor((-1.0, *self.weights))
        for step, indices in enumerate(batches, 1):
            real_batch = next(real_batches, None)
            if real_batch is None:
                real_batches = iter(real_loader)
                real_batch = next(real_batches)
            real_images, real_labels = real_batch
            proxy_batch_labels = proxy_labels[indices].to(device)
            cached_rows = torch.searchsorted(reference_ids, indices).to(device)
            optimizer.zero_grad(set_to_none=True)
            harm_loss = F.cross_entropy(model(real_images.to(device)), real_labels.to(device))
            logits, features = _forward_with_features(model, proxy_images[indices].to(device))
            losses = torch.stack((harm_loss, *_trust_losses(
                logits, features, ref_log_probs[cached_rows], ref_features[cached_rows],
                proxy_batch_labels,
            )))
            total = (losses * loss_weights).sum()
            harm, data, feature, behavior, total_value = torch.cat((losses, total.unsqueeze(0))).detach().tolist()
            logging.info('%s step=%s harm=%.6g data=%.6g feature=%.6g behavior=%.6g total=%.6g',
                         context, step, harm, data, feature, behavior, total_value)
            if not all(map(math.isfinite, (harm, data, feature, behavior, total_value))):
                logging.error('%s step=%s has non-finite losses.', context, step)
                raise FloatingPointError(f'{context} step={step} has non-finite losses.')
            total.backward()
            gradients = [parameter.grad for parameter in model.parameters() if parameter.grad is not None]
            grad_norm = _diagnostic_l2(gradients)
            if not math.isfinite(grad_norm):
                logging.error('%s step=%s has non-finite gradient norm: %s', context, step, grad_norm)
                raise FloatingPointError(f'{context} step={step} has non-finite gradients.')
            raw_step_norm = lr * grad_norm
            gradient_scale = 1.0
            if self.step_budget_ratio is not None and raw_step_norm > 0:
                # Opt-in TAMP refinement only: bound the sum of its5 SGD step
                # lengths relative to the clean trainable-parameter update.
                # Original upload-vector clipping (including BN) stays below.
                maximum_step = self.step_budget_ratio * clean_parameter_norm / self.steps
                gradient_scale = min(1.0, maximum_step / raw_step_norm)
                if gradient_scale < 1:
                    for gradient in gradients:
                        gradient.mul_(gradient_scale)
            logging.info('%s step=%s grad_norm=%.6g raw_step_norm=%.6g grad_scale=%.6g applied_step_norm=%.6g',
                         context, step, grad_norm, raw_step_norm, gradient_scale,
                         raw_step_norm * gradient_scale)
            optimizer.step()

        # The upload is a full local-minus-global state_dict difference. BN
        # buffers come from clean training and share the final vector scaling.
        update = flatten_param(calculate_update(model, w_base)).detach()
        norm_before = update.norm().item()
        if not math.isfinite(norm_before):
            logging.error('%s optimized update norm is non-finite: %s', context, norm_before)
            raise FloatingPointError(f'{context} has a non-finite optimized update norm.')
        if norm_before > clean_norm:
            update.mul_(clean_norm / norm_before)
        norm_after = update.norm().item()
        logging.info('%s steps=%s clean_norm=%.6g norm_before=%.6g norm_after=%.6g '
                     'reference_ms=%.3f attack_ms=%.3f', context, self.steps, clean_norm,
                     norm_before, norm_after, reference_ms, (time.perf_counter() - start) * 1000)
        return update
