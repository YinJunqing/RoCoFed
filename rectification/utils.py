from collections.abc import Mapping, Sequence
from typing import Any, Callable

import torch
import torch.distributed as dist
import torch.nn as nn

__all__ = [
    "InstanceLoss",
    "DistributedConcat",
    "distributed_concat",
    "IndexedDataset",
    "move_batch_to_device",
    "is_root_worker",
    "MultiViewTransform",
]


class InstanceLoss(nn.Module):
    """NT-Xent instance discrimination loss for two aligned augmented batches."""

    def __init__(self, temperature: float):
        super().__init__()
        self.temperature = temperature
        self.criterion = nn.CrossEntropyLoss(reduction="sum")

    def forward(self, z_i: torch.Tensor, z_j: torch.Tensor) -> torch.Tensor:
        batch_size = z_i.size(0)
        scores = self._similarity_scores(z_i, z_j)
        positives = self._positive_scores(scores, batch_size)
        negatives = self._negative_scores(scores, batch_size)
        logits, targets = self._classification_view(positives, negatives)
        loss = self.criterion(logits, targets)
        return loss / logits.size(0)

    def _similarity_scores(self, left_view: torch.Tensor, right_view: torch.Tensor) -> torch.Tensor:
        features = torch.cat([left_view, right_view], dim=0)
        return features.mm(features.t()).div(self.temperature)

    def _positive_scores(self, scores: torch.Tensor, batch_size: int) -> torch.Tensor:
        rows = torch.arange(batch_size * 2, device=scores.device)
        cols = self._positive_columns(batch_size, scores.device)
        return scores[rows, cols].unsqueeze(1)

    def _negative_scores(self, scores: torch.Tensor, batch_size: int) -> torch.Tensor:
        mask = self._negative_mask(batch_size, scores.device)
        return scores[mask].view(batch_size * 2, -1)

    def _classification_view(
        self,
        positives: torch.Tensor,
        negatives: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        logits = torch.cat([negatives, positives], dim=1)
        targets = torch.full(
            (logits.size(0),),
            logits.size(1) - 1,
            dtype=torch.long,
            device=logits.device,
        )
        return logits, targets

    @staticmethod
    def _positive_columns(batch_size: int, device: torch.device) -> torch.Tensor:
        first_half = torch.arange(batch_size, device=device) + batch_size
        second_half = torch.arange(batch_size, device=device)
        return torch.cat([first_half, second_half], dim=0)

    def _negative_mask(self, batch_size: int, device: torch.device) -> torch.Tensor:
        total = batch_size * 2
        row_ids = torch.arange(total, device=device)
        pair_ids = self._positive_columns(batch_size, device)
        keep = torch.ones(total, total, dtype=torch.bool, device=device)
        keep[row_ids, row_ids] = False
        keep[row_ids, pair_ids] = False
        return keep


class DistributedConcat(torch.autograd.Function):
    """Autograd-aware distributed gather used by contrastive loss."""

    @staticmethod
    def forward(ctx, input_tensor):
        world_size = dist.get_world_size()
        rank = dist.get_rank()
        gathered_tensors = [torch.zeros_like(input_tensor) for _ in range(world_size)]
        dist.all_gather(gathered_tensors, input_tensor)
        ctx.rank = rank
        return tuple(gathered_tensors)

    @staticmethod
    def backward(ctx, *grads):
        return grads[ctx.rank]


def distributed_concat(tensor: torch.Tensor) -> torch.Tensor:
    """Concatenate a tensor across distributed workers while preserving gradients."""
    if not dist.is_initialized():
        return tensor
    return torch.cat(DistributedConcat.apply(tensor), dim=0)


class IndexedDataset(torch.utils.data.Dataset):
    """Wrap a dataset so each item also carries its sample index."""

    def __init__(self, dataset: torch.utils.data.Dataset):
        self.dataset = dataset

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, idx: int) -> tuple[Any, int]:
        sample = self.dataset[idx]
        return sample, idx


def move_batch_to_device(data: Any, device=None) -> Any:
    """Recursively move tensors in a nested batch to the requested device."""
    data_type = type(data)
    if isinstance(data, torch.Tensor):
        if device is None:
            if data.is_cuda:
                return data
            return data.cuda(non_blocking=True)
        if data.device == torch.device(device):
            return data
        return data.to(device, non_blocking=True)
    if isinstance(data, Mapping):
        return {key: move_batch_to_device(value, device) for key, value in data.items()}
    if isinstance(data, tuple) and hasattr(data, "_fields"):
        return data_type(*(move_batch_to_device(item, device) for item in data))
    if isinstance(data, Sequence) and not isinstance(data, str):
        return [move_batch_to_device(item, device) for item in data]
    return data


def is_root_worker() -> bool:
    """Return True for single-process execution or distributed rank zero."""
    if dist.is_initialized() and dist.get_rank() != 0:
        return False
    return True


class MultiViewTransform:
    """Apply a sequence of transforms to produce multiple views of one image."""

    def __init__(self, transforms: list[Callable]):
        self.transforms = tuple(transforms)

    def __call__(self, x):
        return tuple(transform(x) for transform in self.transforms)

    def __str__(self) -> str:
        transform_names = ", ".join(str(transform) for transform in self.transforms)
        return f"MultiViewTransform({transform_names})"
