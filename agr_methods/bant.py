"""BANT aggregation adapted to RoCoFed's flattened-update interface.

Reference algorithm: Byzantine ANTidote (BANT), Algorithm 1.  This module is
an independent implementation; the upstream research repository is retained
under ``paper_sources/Bant`` for comparison only.
"""

import torch


class BANT:
    """Stateful trial-loss trust-score aggregation."""

    def __init__(self, momentum_beta=0.5, all_zero_beta=0.001):
        if not 0 < momentum_beta <= 1:
            raise ValueError('momentum_beta must be in (0, 1].')
        if not 0 < all_zero_beta <= 1:
            raise ValueError('all_zero_beta must be in (0, 1].')
        self.momentum_beta = float(momentum_beta)
        self.all_zero_beta = float(all_zero_beta)
        self.previous_scores = {}
        self.last_scores = None

    def aggregate(self, updates, client_ids, server_loss, client_losses):
        """Return the BANT weighted update for the participating clients."""
        self._validate_inputs(updates, client_ids, client_losses)
        losses = torch.as_tensor(
            client_losses, device=updates.device, dtype=updates.dtype
        )
        baseline = torch.as_tensor(
            server_loss, device=updates.device, dtype=updates.dtype
        )
        # Keep the original scoring path running when trial evaluation overflows:
        # a non-finite loss is simply treated as producing no loss improvement.
        losses = torch.where(torch.isfinite(losses), losses, baseline)
        improvements = torch.clamp(baseline - losses, min=0)
        improvement_sum = improvements.sum()

        if improvement_sum.item() > 0:
            current_scores = improvements / improvement_sum
            beta = self.momentum_beta
        else:
            current_scores = torch.full_like(improvements, 1.0 / len(client_ids))
            beta = self.all_zero_beta

        initial_score = 1.0 / len(client_ids)
        previous = torch.tensor(
            [self.previous_scores.get(int(cid), initial_score) for cid in client_ids],
            device=updates.device,
            dtype=updates.dtype,
        )
        momentum_scores = (1 - beta) * previous + beta * current_scores

        # Algorithm 1 excludes any update that does not reduce the trial loss.
        effective_scores = torch.where(
            current_scores > 0, momentum_scores, torch.zeros_like(momentum_scores)
        )
        score_sum = effective_scores.sum()
        if score_sum.item() <= 0:
            effective_scores = current_scores
            score_sum = effective_scores.sum()
        effective_scores = effective_scores / score_sum

        # Preserve the pre-indicator momentum, matching the reference code.
        for cid, score in zip(client_ids, momentum_scores.detach().cpu().tolist()):
            self.previous_scores[int(cid)] = float(score)
        self.last_scores = effective_scores.detach().cpu()
        return torch.matmul(effective_scores, updates)

    @staticmethod
    def _validate_inputs(updates, client_ids, client_losses):
        if updates.ndim != 2 or updates.shape[0] == 0:
            raise ValueError('updates must be a non-empty 2D tensor.')
        if len(client_ids) != updates.shape[0]:
            raise ValueError('client_ids and updates must have the same length.')
        if len(client_losses) != updates.shape[0]:
            raise ValueError('client_losses and updates must have the same length.')
