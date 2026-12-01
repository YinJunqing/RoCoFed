import sys
import unittest

import torch

_test_argv = sys.argv
sys.argv = [sys.argv[0]]
from agr_methods.bant import BANT
from agr_methods.fedlaw import FedLAW
sys.argv = _test_argv


class BANTTests(unittest.TestCase):

    def test_non_improving_update_is_excluded(self):
        defense = BANT(momentum_beta=0.5)
        updates = torch.tensor([[1.0, 0.0], [0.0, 1.0]])

        result = defense.aggregate(
            updates, client_ids=[10, 20], server_loss=2.0,
            client_losses=[1.0, 3.0],
        )

        torch.testing.assert_close(result, torch.tensor([1.0, 0.0]))
        torch.testing.assert_close(defense.last_scores, torch.tensor([1.0, 0.0]))

    def test_all_zero_improvements_fall_back_to_uniform(self):
        defense = BANT()
        updates = torch.tensor([[2.0, 0.0], [0.0, 2.0]])

        result = defense.aggregate(
            updates, client_ids=[1, 2], server_loss=1.0,
            client_losses=[2.0, 3.0],
        )

        torch.testing.assert_close(result, torch.tensor([1.0, 1.0]))

    def test_non_finite_client_losses_are_treated_as_no_improvement(self):
        defense = BANT(momentum_beta=0.5)
        updates = torch.tensor([
            [1.0, 0.0],
            [0.0, 1.0],
            [2.0, 2.0],
        ])

        result = defense.aggregate(
            updates,
            client_ids=[10, 20, 30],
            server_loss=2.0,
            client_losses=[1.0, float('nan'), float('inf')],
        )

        torch.testing.assert_close(result, torch.tensor([1.0, 0.0]))
        torch.testing.assert_close(
            defense.last_scores, torch.tensor([1.0, 0.0, 0.0])
        )

    def test_all_non_finite_client_losses_use_original_uniform_fallback(self):
        defense = BANT()
        updates = torch.tensor([[2.0, 0.0], [0.0, 2.0]])

        result = defense.aggregate(
            updates,
            client_ids=[10, 20],
            server_loss=1.0,
            client_losses=[float('nan'), float('inf')],
        )

        torch.testing.assert_close(result, torch.tensor([1.0, 1.0]))
        torch.testing.assert_close(defense.last_scores, torch.tensor([0.5, 0.5]))


class FedLAWTests(unittest.TestCase):

    def test_sparse_capped_projection_constraints(self):
        values = torch.tensor([0.9, 0.4, 0.2, -0.1])

        result = FedLAW.project_sparse_capped_simplex(
            values, active_count=3, cap=0.5
        )

        self.assertAlmostEqual(result.sum().item(), 1.0, places=6)
        self.assertLessEqual(torch.count_nonzero(result).item(), 3)
        self.assertGreaterEqual(result.min().item(), 0.0)
        self.assertLessEqual(result.max().item(), 0.5 + 1e-7)

    def test_provisional_and_final_updates_use_expected_weight_sets(self):
        defense = FedLAW(
            alpha=1.0,
            beta=0.1,
            sparsity_start_round=0,
            sparsity_end_round=0,
            final_active_ratio=0.5,
            weight_cap=1.0,
            gram_diagonal=0.0,
        )
        updates = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
        probe_updates = torch.tensor([[1.0, 0.0], [0.0, 1.0]])

        provisional = defense.provisional_update(updates, client_ids=[3, 7])
        result = defense.aggregate(
            updates,
            probe_updates,
            probe_losses=[0.0, 10.0],
            client_ids=[3, 7],
            round_number=1,
        )

        torch.testing.assert_close(provisional, torch.tensor([0.5, 0.5]))
        torch.testing.assert_close(result, torch.tensor([1.0, 0.0]))
        self.assertAlmostEqual(defense.last_weights.sum().item(), 1.0, places=6)


if __name__ == '__main__':
    unittest.main()
