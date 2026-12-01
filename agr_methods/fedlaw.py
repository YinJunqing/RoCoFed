"""FedLAW aggregation adapted to RoCoFed's flattened-update interface.

This is an independent implementation of Algorithm 2 from "Byzantine-Robust
Federated Learning with Learnable Aggregation Weights".  It keeps the method
state separate from the server and introduces no third-party dependencies.
"""

import torch


class FedLAW:
    """Learn sparse, capped aggregation weights across communication rounds."""

    def __init__(
        self,
        alpha=0.01,
        beta=0.0001,
        sparsity_start_round=8,
        sparsity_end_round=50,
        final_active_ratio=None,
        weight_cap=None,
        weight_bound_slack=0.05,
        malicious_ratio=0.0,
        gram_diagonal=1e-6,
    ):
        if alpha <= 0 or beta <= 0:
            raise ValueError('alpha and beta must be positive.')
        if sparsity_start_round < 0 or sparsity_end_round < sparsity_start_round:
            raise ValueError('Invalid FedLAW sparsity schedule.')
        if final_active_ratio is not None and not 0 < final_active_ratio <= 1:
            raise ValueError('final_active_ratio must be in (0, 1].')
        if weight_cap is not None and not 0 < weight_cap <= 1:
            raise ValueError('weight_cap must be in (0, 1].')

        self.alpha = float(alpha)
        self.beta = float(beta)
        self.sparsity_start_round = int(sparsity_start_round)
        self.sparsity_end_round = int(sparsity_end_round)
        self.final_active_ratio = final_active_ratio
        self.weight_cap = weight_cap
        self.weight_bound_slack = float(weight_bound_slack)
        self.malicious_ratio = float(malicious_ratio)
        self.gram_diagonal = float(gram_diagonal)
        self.client_weights = {}
        self.last_weights = None
        self.last_preprojection = None

    def current_weights(self, client_ids, device, dtype):
        """Return normalized persistent weights for the current participants."""
        if not client_ids:
            raise ValueError('client_ids must not be empty.')
        initial_weight = 1.0 / len(client_ids)
        weights = torch.tensor(
            [self.client_weights.get(int(cid), initial_weight) for cid in client_ids],
            device=device,
            dtype=dtype,
        )
        total = weights.sum()
        if total.item() <= 0 or not torch.isfinite(total):
            return torch.full_like(weights, initial_weight)
        return weights / total

    def provisional_update(self, updates, client_ids):
        """Server step 1: form the temporary model update using current weights."""
        self._validate_update_matrix(updates, client_ids, 'updates')
        weights = self.current_weights(client_ids, updates.device, updates.dtype)
        return torch.matmul(weights, updates)

    def aggregate(self, updates, probe_updates, probe_losses, client_ids, round_number):
        """Learn weights from the probe pass and aggregate the original updates."""
        self._validate_update_matrix(updates, client_ids, 'updates')
        self._validate_update_matrix(probe_updates, client_ids, 'probe_updates')
        if probe_updates.shape != updates.shape:
            raise ValueError('updates and probe_updates must have identical shapes.')
        if len(probe_losses) != updates.shape[0]:
            raise ValueError('probe_losses and updates must have the same length.')

        losses = torch.as_tensor(
            probe_losses, device=updates.device, dtype=updates.dtype
        )

        weights = self.current_weights(client_ids, updates.device, updates.dtype)
        gradients = -updates / self.alpha
        probe_gradients = -probe_updates / self.alpha

        # G^T (G_tilde w) is evaluated without materializing the n-by-n Gram
        # matrix, reducing the temporary memory from O(n^2) to O(nd).
        weighted_probe_gradient = torch.matmul(weights, probe_gradients)
        gram_times_weights = torch.mv(gradients, weighted_probe_gradient)
        if self.gram_diagonal:
            gram_times_weights = gram_times_weights + self.gram_diagonal * weights

        preprojection = (
            weights
            + self.alpha * self.beta * gram_times_weights
            - self.beta * losses
        )
        active_count = self._active_count(len(client_ids), round_number)
        cap = self._cap(len(client_ids), active_count)
        learned_weights = self.project_sparse_capped_simplex(
            preprojection, active_count, cap
        ).to(device=updates.device, dtype=updates.dtype)

        for cid, weight in zip(client_ids, learned_weights.detach().cpu().tolist()):
            self.client_weights[int(cid)] = float(weight)
        self.last_preprojection = preprojection.detach().cpu()
        self.last_weights = learned_weights.detach().cpu()
        return torch.matmul(learned_weights, updates)

    def _active_count(self, participant_count, round_number):
        if self.final_active_ratio is None:
            final_count = int((1 - self.malicious_ratio) * participant_count)
        else:
            final_count = int(self.final_active_ratio * participant_count)
        final_count = min(participant_count, max(1, final_count))

        epoch = max(0, int(round_number) - 1)
        if epoch <= self.sparsity_start_round:
            return participant_count
        if epoch >= self.sparsity_end_round:
            return final_count
        width = self.sparsity_end_round - self.sparsity_start_round
        if width == 0:
            return final_count
        progress = (epoch - self.sparsity_start_round) / width
        value = participant_count + progress * (final_count - participant_count)
        return min(participant_count, max(1, int(value)))

    def _cap(self, participant_count, active_count):
        if self.weight_cap is not None:
            cap = self.weight_cap
        else:
            denominator = int(
                (1 - self.weight_bound_slack - self.malicious_ratio)
                * participant_count
            )
            cap = 1.0 / max(1, denominator)
        # Projection is feasible only when active_count * cap >= 1.
        return min(1.0, max(float(cap), 1.0 / active_count))

    @staticmethod
    def project_sparse_capped_simplex(values, active_count, cap, iterations=100):
        """Project top-k entries onto {w: sum(w)=1, 0<=w_i<=cap}."""
        if values.ndim != 1 or values.numel() == 0:
            raise ValueError('values must be a non-empty 1D tensor.')
        active_count = min(int(active_count), values.numel())
        if active_count < 1:
            raise ValueError('active_count must be positive.')
        if cap <= 0 or cap > 1 or active_count * cap < 1 - 1e-12:
            raise ValueError('The requested capped-simplex projection is infeasible.')

        work = values.detach().to(dtype=torch.float64)
        selected_values, selected_indices = torch.topk(work, active_count)
        lower = torch.min(selected_values - cap)
        upper = torch.max(selected_values)
        for _ in range(iterations):
            threshold = (lower + upper) / 2
            projected = torch.clamp(selected_values - threshold, min=0, max=cap)
            if projected.sum().item() > 1:
                lower = threshold
            else:
                upper = threshold

        selected = torch.clamp(selected_values - upper, min=0, max=cap)
        residual = 1.0 - selected.sum().item()
        if abs(residual) > 1e-10:
            room = cap - selected if residual > 0 else selected
            for idx in torch.argsort(room, descending=True).tolist():
                adjustment = min(abs(residual), room[idx].item())
                selected[idx] += adjustment if residual > 0 else -adjustment
                residual += -adjustment if residual > 0 else adjustment
                if abs(residual) <= 1e-10:
                    break

        result = torch.zeros_like(work)
        result[selected_indices] = selected
        return result.to(dtype=values.dtype, device=values.device)

    @staticmethod
    def _validate_update_matrix(updates, client_ids, name):
        if updates.ndim != 2 or updates.shape[0] == 0:
            raise ValueError(f'{name} must be a non-empty 2D tensor.')
        if len(client_ids) != updates.shape[0]:
            raise ValueError(f'client_ids and {name} must have the same length.')
