import logging
from typing import NamedTuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from param_managers.common_params import common_params


class RoCoFedBatchViews(NamedTuple):
    weak: torch.Tensor
    query: torch.Tensor
    key: torch.Tensor
    mixed: torch.Tensor
    mix_index: torch.Tensor
    mix_lambda: torch.Tensor


class MixupBatch(NamedTuple):
    samples: torch.Tensor
    shuffled_indices: torch.Tensor
    lambdas: torch.Tensor


class EncoderOutputs(NamedTuple):
    weak_feature: torch.Tensor
    weak_logits: torch.Tensor
    query_feature: torch.Tensor
    query_logits: torch.Tensor
    key_feature: torch.Tensor
    key_logits: torch.Tensor
    mix_feature: torch.Tensor
    mix_logits: torch.Tensor


class RectifiedTargets(NamedTuple):
    labels: torch.Tensor
    query_targets: torch.Tensor
    key_targets: torch.Tensor
    mixed_clean_targets: torch.Tensor
    mixed_noisy_targets: torch.Tensor


def build_head(
    input_dim: int,
    hidden_dim: int,
    output_dim: int,
    use_dropout: bool = False,
    dropout: float = 0.25,
    output_bn: bool = True,
) -> nn.Sequential:
    """Build the projection/classification MLP used by RoCoFed CLR."""
    layers: list[nn.Module] = [
        nn.Linear(input_dim, hidden_dim),
        nn.BatchNorm1d(hidden_dim),
        nn.ReLU(inplace=True),
    ]
    if use_dropout:
        layers.append(nn.Dropout(p=dropout))
    layers.append(nn.Linear(hidden_dim, output_dim))
    if output_bn:
        layers.append(nn.BatchNorm1d(output_dim))
    return nn.Sequential(*layers)


class BatchMixup:
    """Batch-level mixup used by RoCoFed's label rectification head."""

    def __init__(self, alpha: float):
        self.alpha = alpha

    def __call__(self, inputs: torch.Tensor) -> MixupBatch:
        batch_size = inputs.size(0)
        shuffled_indices = torch.randperm(batch_size, device=inputs.device)
        lam_value = np.random.beta(self.alpha, self.alpha)
        lambdas = torch.full((batch_size,), lam_value, dtype=torch.float, device=inputs.device)
        lambdas = torch.maximum(lambdas, 1.0 - lambdas)
        view_shape = [-1] + [1] * (inputs.dim() - 1)
        mixed = inputs.mul(lambdas.view(view_shape)).add(inputs[shuffled_indices].mul(1.0 - lambdas.view(view_shape)))
        return MixupBatch(mixed, shuffled_indices, lambdas.unsqueeze(1))


class LabelRectificationWrapper(nn.Module):

    def __init__(
        self,
        encoder_type,
        in_dim: int,
        num_cluster: int,
        fea_dim: int = 128,
        T: float = 0.07,
        mixup_alpha: float = 1.0,
        num_samples: int = 0,
        scale1: float = 0.0,
        scale2: float = 1.0,
    ):
        if callable(encoder_type):
            encoder_name = encoder_type.__name__
        else:
            encoder_name = encoder_type
        encoder_type = self._str_to_encoder_class(encoder_name)
        super().__init__()
        self.T = T
        self.num_cluster = num_cluster
        self.warmup = False
        self.in_dim = in_dim
        self.fea_dim = fea_dim
        self.mixup_alpha = mixup_alpha
        self.scale1 = scale1
        self.scale2 = scale2
        self.num_samples = num_samples
        self.batch_mixup = BatchMixup(mixup_alpha)
        self.encoder_q = encoder_type()
        self.projector_q = build_head(self.in_dim, self.in_dim, self.fea_dim, use_dropout=False)
        self.classifier_q = build_head(self.in_dim, self.in_dim, self.num_cluster, use_dropout=True)
        self.register_buffer('prototypes', torch.randn(self.num_cluster, fea_dim))
        self.prototypes = F.normalize(self.prototypes, dim=1)

    def _str_to_encoder_class(self, encoder_name: str):
        """Resolve a supported encoder name to its class."""
        encoder_name = encoder_name.lower()
        if encoder_name == 'resnet18':
            from models.backbones.preact_resnet import ResNet18
            return ResNet18
        elif encoder_name == 'resnet34':
            from models.backbones.preact_resnet import ResNet34
            return ResNet34
        else:
            raise ValueError('Error')

    def register_rectification_buffers(self, num_samples: int, num_clusters: int) -> None:
        self.register_buffer('confidences', torch.zeros(num_samples))
        self.register_buffer('context_assignments', torch.zeros(num_samples, num_clusters))

    def inference(self, im_w, im_q, im_k):
        raise NotImplementedError

    def forward_contrastive_loss(self, q, k, indices):
        raise NotImplementedError

    def forward_reg_loss(self, pred_logits: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return entropy and negative-entropy regularizers for cluster logits."""
        pred_softmax = F.softmax(pred_logits, dim=1)
        ent_loss = -(pred_softmax * F.log_softmax(pred_logits, dim=1)).sum(dim=1).mean()
        prob_mean = pred_softmax.mean(dim=0)
        ne_loss = (prob_mean * prob_mean.log()).sum()
        return (ent_loss, ne_loss)

    def forward_loss(self, im_w, im_q, im_k, indices):
        raise NotImplementedError

    def _soft_cross_entropy(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        return -(targets * F.log_softmax(logits, dim=1)).sum(dim=1).mean()

    def _blend_targets(self, base: torch.Tensor, anchor: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        return base.mul(1.0 - weight).add(anchor.mul(weight))

    def _batch_pseudo_targets(self, indices: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        sample_ids = indices.to(common_params.device)
        labels = self.pseudo_labels[sample_ids]
        confidence = self.confidences[sample_ids].unsqueeze(1)
        one_hot = F.one_hot(labels, self.num_cluster).float().to(common_params.device)
        return labels, confidence, one_hot

    def build_rectified_targets(
        self,
        query_logits: torch.Tensor,
        key_logits: torch.Tensor,
        confidence: torch.Tensor,
        noisy_targets: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        query_prob = F.softmax(query_logits.detach(), dim=1)
        key_prob = F.softmax(key_logits.detach(), dim=1)
        correction_strength = confidence * self.scale1
        query_targets = self._blend_targets(key_prob, noisy_targets, correction_strength)
        key_targets = self._blend_targets(query_prob, noisy_targets, correction_strength)
        return query_targets, key_targets

    def build_mixed_targets(
        self,
        query_logits: torch.Tensor,
        key_logits: torch.Tensor,
        confidence: torch.Tensor,
        noisy_targets: torch.Tensor,
        mixed_count: int,
        mix_randind: torch.Tensor,
        mix_lam: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        query_prob = F.softmax(query_logits.detach(), dim=1)
        key_prob = F.softmax(key_logits.detach(), dim=1)
        model_belief = (query_prob + key_prob) * 0.5
        corrected_targets = self._blend_targets(model_belief, noisy_targets, confidence * self.scale2)
        expanded_corrected = self._expand_for_mixed_views(corrected_targets, mixed_count, query_logits.size(0))
        expanded_noisy = self._expand_for_mixed_views(noisy_targets, mixed_count, query_logits.size(0))
        return (
            self._mix_targets(expanded_corrected, mix_randind, mix_lam),
            self._mix_targets(expanded_noisy, mix_randind, mix_lam),
        )

    def collect_rectification_targets(
        self,
        query_logits: torch.Tensor,
        key_logits: torch.Tensor,
        mixed_features: torch.Tensor,
        mix_randind: torch.Tensor,
        mix_lam: torch.Tensor,
        indices: torch.Tensor,
    ) -> RectifiedTargets:
        labels, confidence, noisy_targets = self._batch_pseudo_targets(indices)
        query_targets, key_targets = self.build_rectified_targets(
            query_logits,
            key_logits,
            confidence,
            noisy_targets,
        )
        mixed_clean_targets, mixed_noisy_targets = self.build_mixed_targets(
            query_logits,
            key_logits,
            confidence,
            noisy_targets,
            mixed_features.size(0),
            mix_randind,
            mix_lam,
        )
        return RectifiedTargets(labels, query_targets, key_targets, mixed_clean_targets, mixed_noisy_targets)

    def _expand_for_mixed_views(
        self,
        targets: torch.Tensor,
        mixed_count: int,
        base_count: int,
    ) -> torch.Tensor:
        repeat_count = mixed_count // base_count
        return targets.repeat((repeat_count, 1))

    def _mix_targets(
        self,
        targets: torch.Tensor,
        mix_randind: torch.Tensor,
        mix_lam: torch.Tensor,
    ) -> torch.Tensor:
        return targets[mix_randind].mul(1.0 - mix_lam).add(targets.mul(mix_lam))

    def _alignment_logits(self, mixed_features: torch.Tensor) -> torch.Tensor:
        return mixed_features.mm(self.prototypes.t()).div(self.T)

    def classification_objective(
        self,
        query_logits: torch.Tensor,
        key_logits: torch.Tensor,
        mix_logits: torch.Tensor,
        targets: RectifiedTargets,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self.warmup:
            view_loss = F.cross_entropy(query_logits, targets.labels) + F.cross_entropy(key_logits, targets.labels)
            mix_loss = self._soft_cross_entropy(mix_logits, targets.mixed_noisy_targets)
            return view_loss, mix_loss
        view_loss = (
            self._soft_cross_entropy(query_logits, targets.query_targets)
            + self._soft_cross_entropy(key_logits, targets.key_targets)
        )
        mix_loss = self._soft_cross_entropy(mix_logits, targets.mixed_clean_targets)
        return view_loss, mix_loss

    def alignment_objective(self, mixed_features: torch.Tensor, targets: RectifiedTargets) -> torch.Tensor:
        align_logits = self._alignment_logits(mixed_features)
        target = targets.mixed_noisy_targets if self.warmup else targets.mixed_clean_targets
        return self._soft_cross_entropy(align_logits, target)

    def compute_rectification_losses(
        self,
        query_logits: torch.Tensor,
        key_logits: torch.Tensor,
        mix_logits: torch.Tensor,
        mixed_features: torch.Tensor,
        mix_randind: torch.Tensor,
        mix_lam: torch.Tensor,
        indices: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        with torch.no_grad():
            rectified_targets = self.collect_rectification_targets(
                query_logits,
                key_logits,
                mixed_features,
                mix_randind,
                mix_lam,
                indices,
            )
        view_loss, mix_loss = self.classification_objective(query_logits, key_logits, mix_logits, rectified_targets)
        align_loss = self.alignment_objective(mixed_features, rectified_targets)
        return view_loss, mix_loss, align_loss

    def forward(self, im_w, im_q, im_k, indices):
        outputs = self.forward_loss(im_w, im_q, im_k, indices)
        return outputs

class SimCLRWrapper(LabelRectificationWrapper):

    def __init__(self, encoder_type, in_dim, num_cluster, fea_dim=128, T=0.07, mixup_alpha=1.0, num_samples=0, scale1=0.0, scale2=1.0):
        super().__init__(encoder_type=encoder_type, in_dim=in_dim, num_cluster=num_cluster, fea_dim=fea_dim, mixup_alpha=mixup_alpha, num_samples=num_samples, scale1=scale1, scale2=scale2, T=T)
        print('init: ', self.scale1, self.scale2)
        logging.info(f'SimCLRWrapper initialized with scale1: {self.scale1}, scale2: {self.scale2}')
        from rectification.utils import InstanceLoss
        self.loss = InstanceLoss(T)

    def _prepare_views(self, im_w: torch.Tensor, im_q: torch.Tensor, im_k: torch.Tensor) -> RoCoFedBatchViews:
        weak = im_w.to(common_params.device)
        query = im_q.to(common_params.device)
        key = im_k.to(common_params.device)
        mixed = self.batch_mixup(torch.cat([weak, query, key]))
        return RoCoFedBatchViews(weak, query, key, mixed.samples, mixed.shuffled_indices, mixed.lambdas)

    def _encode_views(self, views: RoCoFedBatchViews) -> tuple[torch.Tensor, torch.Tensor]:
        encoder_input = torch.cat([views.weak, views.mixed, views.query, views.key], dim=0)
        embeddings = self.encoder_q.embed(encoder_input.to(common_params.device))
        projected = F.normalize(self.projector_q(embeddings), dim=1)
        logits = self.classifier_q(embeddings)
        return projected, logits

    def _split_encoded_views(self, views: RoCoFedBatchViews, features: torch.Tensor, logits: torch.Tensor) -> EncoderOutputs:
        split_sizes = [views.weak.size(0), views.mixed.size(0), views.query.size(0), views.key.size(0)]
        weak_feature, mix_feature, query_feature, key_feature = features.split(split_sizes)
        weak_logits, mix_logits, query_logits, key_logits = logits.split(split_sizes)
        return EncoderOutputs(
            weak_feature=weak_feature,
            weak_logits=weak_logits,
            query_feature=query_feature,
            query_logits=query_logits,
            key_feature=key_feature,
            key_logits=key_logits,
            mix_feature=mix_feature,
            mix_logits=mix_logits,
        )

    def _project_batch(self, im_w: torch.Tensor, im_q: torch.Tensor, im_k: torch.Tensor) -> tuple[EncoderOutputs, RoCoFedBatchViews]:
        views = self._prepare_views(im_w, im_q, im_k)
        features, logits = self._encode_views(views)
        return self._split_encoded_views(views, features, logits), views

    def inference(self, im_w, im_q, im_k):
        encoded, views = self._project_batch(im_w, im_q, im_k)
        return (
            encoded.weak_feature,
            encoded.weak_logits,
            encoded.query_feature,
            encoded.query_logits,
            encoded.key_feature,
            encoded.key_logits,
            encoded.mix_feature,
            encoded.mix_logits,
            views.mix_index,
            views.mix_lambda,
        )

    def forward_contrastive_loss(self, q1, q2, indices):
        del indices
        from rectification.utils import distributed_concat

        q1 = distributed_concat(q1)
        q2 = distributed_concat(q2)
        contrastive_loss = self.loss(q1, q2)
        return contrastive_loss

    def forward_loss(self, im_w, im_q, im_k, indices):
        encoded, views = self._project_batch(im_w, im_q, im_k)
        contrastive_loss = self.forward_contrastive_loss(encoded.query_feature, encoded.key_feature, indices)
        cls_loss1, cls_loss2, align_loss = self.compute_rectification_losses(
            encoded.query_logits,
            encoded.key_logits,
            encoded.mix_logits,
            encoded.mix_feature,
            views.mix_index,
            views.mix_lambda,
            indices,
        )
        regularized_logits = torch.cat([encoded.query_logits, encoded.key_logits, encoded.mix_logits], dim=0)
        ent_loss, ne_loss = self.forward_reg_loss(regularized_logits)
        return contrastive_loss, cls_loss1, cls_loss2, ent_loss, ne_loss, align_loss
