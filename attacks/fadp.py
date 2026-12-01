"""Stage-1 FADP for the local RoCoFed simulation."""
import copy
import logging
import math
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

from attacks.adversary import Adversary
from param_managers.common_params import common_params
from param_managers.data_related_params import dataset_related_params


class FADPAdversary(Adversary):
    def __init__(self, adversary_list=None, adversary_id=None):
        super().__init__(adversary_list, adversary_id)
        self.steps = common_params.fadp_steps
        self.lr = common_params.fadp_lr
        self.lambda_feat = common_params.fadp_lambda_feat
        self.lambda_pres = common_params.fadp_lambda_pres
        self.proto_cap = common_params.fadp_proto_cap_per_class
        self.microbatch = common_params.fadp_microbatch_size
        self.use_aug = common_params.fadp_use_aug
        if (self.steps < 1 or self.proto_cap < 1 or self.microbatch < 1
                or not all(math.isfinite(v) for v in (self.lr, self.lambda_feat, self.lambda_pres))
                or self.lr <= 0 or min(self.lambda_feat, self.lambda_pres) < 0):
            raise ValueError('Invalid FADP optimization parameters')
        self.model = None
        self.round_id = None

    def begin_round(self, global_model, round_id):
        """Use only the round-start global-model snapshot; never modify the server model."""
        self.round_id = round_id
        self.model = None
        if global_model is None or not isinstance(getattr(global_model, 'linear', None), nn.Linear):
            logging.warning('FADP round=%s: proxy unavailable; fallback to label flipping', round_id)
            return
        self.model = copy.deepcopy(global_model).eval().requires_grad_(False)

    def end_round(self):
        self.model = None

    def _forward(self, x):
        # The CIFAR backbones expose embed(); Tiny-ImageNet does not.
        # Capture the actual classifier input, with only one backbone forward.
        features = []
        handle = self.model.linear.register_forward_pre_hook(
            lambda module, args: features.append(args[0]))
        try:
            logits = self.model(x)
        finally:
            handle.remove()
        if len(features) != 1 or features[0].ndim != 2:
            raise RuntimeError('FADP expected one [B,D] classifier input')
        return logits, features[0]

    @staticmethod
    def _flip(labels, num_classes):
        if num_classes < 2:
            raise ValueError('FADP requires at least two classes')
        # Existing SLF reverses classes; for odd C it has a fixed point.
        # Use a cyclic permutation only in that case (leave SLF unchanged).
        if num_classes % 2:
            return (labels + 1) % num_classes
        return num_classes - 1 - labels

    @torch.no_grad()
    def _prototypes(self, targets, images_all, indices_class, generator):
        prototypes = {}
        for cls in targets.unique().tolist():
            indices = indices_class[cls]
            if not len(indices):
                continue
            # Sample at most cap indices, without materializing the full image subset.
            chosen = torch.randperm(len(indices), generator=generator)[:self.proto_cap].tolist()
            selected = [indices[i] for i in chosen]
            feature_sum = None
            for start in range(0, len(selected), self.microbatch):
                batch = images_all[selected[start:start + self.microbatch]].to(targets.device)
                _, features = self._forward(batch)
                partial = features.sum(dim=0)
                feature_sum = partial if feature_sum is None else feature_sum + partial
            prototypes[cls] = feature_sum / len(selected)
        return prototypes

    @staticmethod
    def _augment(x, generator):
        # Same crop/flip types as the project's normal CIFAR/Tiny training transforms.
        # A private CPU generator leaves the global RNG unchanged.
        h, w = x.shape[-2:]
        padded = F.pad(x, (4, 4, 4, 4))
        offsets = torch.randint(0, 9, (len(x), 2), generator=generator).tolist()
        flips = torch.rand(len(x), generator=generator).tolist()
        crops = []
        for i, ((top, left), flip) in enumerate(zip(offsets, flips)):
            crop = padded[i, :, top:top+h, left:left+w]
            crops.append(crop.flip(-1) if flip < 0.5 else crop)
        return torch.stack(crops)

    def mod_data(self, image, label, images_all, indices_class, client_id):
        """Return a new (images, labels) pair; original condensation is immutable."""
        if not len(label):
            return image.detach().clone(), label.detach().clone()
        if label.ndim != 1 or label.dtype != torch.long or image.ndim != 4 or len(image) != len(label):
            raise ValueError('FADP expects [N,C,H,W] images and [N] long labels')
        n_classes = dataset_related_params.num_classes
        if label.min().item() < 0 or label.max().item() >= n_classes:
            raise ValueError('FADP received labels outside the configured class range')
        targets = self._flip(label.detach().clone(), n_classes)
        clean = image.detach().clone()
        if self.model is None:
            logging.warning('FADP round=%s client=%s: SLF fallback', self.round_id, client_id)
            return clean, targets
        if not torch.isfinite(clean).all():
            raise FloatingPointError('FADP received non-finite condensed images')
        if clean.is_cuda:
            torch.cuda.synchronize(clean.device)
        started = time.perf_counter()
        generator = torch.Generator().manual_seed(
            (dataset_related_params.seed + 1000003 * int(self.round_id) + int(client_id)) % (2**63 - 1))
        prototypes = self._prototypes(targets, images_all, indices_class, generator)
        available = torch.tensor([int(k) in prototypes for k in targets.tolist()],
                                 device=targets.device, dtype=torch.bool)
        # The native condenser uses unconstrained normalized floats; do not clamp.
        # The original server conversion/training paths are left untouched.
        with torch.enable_grad():
            poisoned = clean.clone().requires_grad_(True)
            optimizer = torch.optim.Adam([poisoned], lr=self.lr)
            n = len(targets)
            for step in range(self.steps):
                optimizer.zero_grad(set_to_none=True)
                totals = torch.zeros(3, device=clean.device)
                for start in range(0, n, self.microbatch):
                    end = min(start + self.microbatch, n)
                    batch = poisoned[start:end]
                    y = targets[start:end]
                    logits, features = self._forward(self._augment(batch, generator) if self.use_aug else batch)
                    cls_loss = F.cross_entropy(logits, y, reduction='sum') / n
                    mask = available[start:end]
                    if mask.any():
                        expected = torch.stack([prototypes[int(k)] for k in y[mask].tolist()])
                        feat_loss = (features[mask] - expected).square().sum() / n
                    else:
                        feat_loss = features.new_zeros(())
                    pres_loss = (batch - clean[start:end]).square().sum() / n
                    loss = cls_loss + self.lambda_feat * feat_loss + self.lambda_pres * pres_loss
                    if not torch.isfinite(loss):
                        raise FloatingPointError(f'Non-finite FADP loss: client={client_id}, step={step}')
                    loss.backward()
                    totals += torch.stack((cls_loss.detach(), feat_loss.detach(), pres_loss.detach()))
                if poisoned.grad is None or not torch.isfinite(poisoned.grad).all():
                    raise FloatingPointError(f'Non-finite/missing FADP gradient: client={client_id}, step={step}')
                optimizer.step()
                if not torch.isfinite(poisoned).all():
                    raise FloatingPointError(f'Non-finite FADP images: client={client_id}, step={step}')
                if step == 0 or step == self.steps - 1:
                    logging.info('FADP round=%s client=%s step=%s/%s cls=%.6g feat=%.6g pres=%.6g',
                                 self.round_id, client_id, step + 1, self.steps, *totals.tolist())
        if clean.is_cuda:
            torch.cuda.synchronize(clean.device)
        logging.info('FADP round=%s client=%s n=%s proto_classes=%s coverage=%.4f elapsed_s=%.4f',
                     self.round_id, client_id, len(targets), len(prototypes),
                     available.float().mean().item(), time.perf_counter() - started)
        return poisoned.detach(), targets
