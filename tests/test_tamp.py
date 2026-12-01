import copy
import pickle
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import TensorDataset

from attacks.tamp import TAMPAdversary, _balanced_proxy_batch, _trust_losses
from param_managers.RoCoFed_params import RoCoFed_params
from param_managers.common_params import common_params
from roles.client import Client
from roles.role_utils import calculate_update, flatten_param


class TAMPTests(unittest.TestCase):
    def setUp(self):
        generator = torch.Generator().manual_seed(69)
        self.images = torch.randn(4, 3, generator=generator)
        self.labels = torch.tensor([0, 2, 2, 0])
        self.dataset = TensorDataset(self.images, self.labels)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(42)
            self.base = nn.Sequential(nn.BatchNorm1d(3), nn.Linear(3, 3))
        self.clean = copy.deepcopy(self.base)
        with torch.no_grad():
            self.clean[-1].weight.mul_(1.05)
            self.clean[0].running_mean.add_(0.04)
            self.clean[0].running_var.mul_(1.02)
            self.clean[0].num_batches_tracked.add_(1)
        self.context = dict(local_lr=0.01, seed=42, client_id=1, round_number=2, num_classes=3)

    def adversary(self, **overrides):
        config = dict(tamp_steps=1, tamp_real_batch_size=4, tamp_proxy_batch_size=4,
                      tamp_lambda_data=1.0, tamp_lambda_feature=1.0,
                      tamp_lambda_behavior=1.0, tamp_lr=None)
        config.update(overrides)
        return TAMPAdversary([1], SimpleNamespace(**config))

    def test_losses_match_ce_centroid_distance_and_forward_kl(self):
        logits = torch.tensor([[2.0, 0.0], [0.0, 1.0], [1.0, 3.0]], requires_grad=True)
        features = torch.tensor([[2.0, 0.0], [0.0, 2.0], [0.0, 3.0]], requires_grad=True)
        labels = torch.tensor([0, 0, 1])
        ref_probs = torch.tensor([[0.4, 0.6], [0.8, 0.2], [0.3, 0.7]])
        data, feature, behavior = _trust_losses(
            logits, features, ref_probs.log(), torch.zeros_like(features), labels,
        )
        probs = logits.softmax(dim=1)
        expected_kl = (probs * (probs.log() - ref_probs.log())).sum(dim=1).mean()
        torch.testing.assert_close(data, F.cross_entropy(logits, labels))
        torch.testing.assert_close(feature, ((torch.tensor([1.0, 1.0]).norm() + 3.0) / 2))
        torch.testing.assert_close(behavior, expected_kl)
        torch.testing.assert_close(torch.autograd.grad(behavior, logits)[0],
                                   torch.autograd.grad(expected_kl, logits)[0])
        _, same_feat, same_kl = _trust_losses(
            logits, features, logits.detach().log_softmax(dim=1), features.detach(), labels,
        )
        torch.testing.assert_close(torch.stack((same_feat, same_kl)), torch.zeros(2))

    def test_balanced_batches_handle_short_classes(self):
        labels = torch.tensor([0, 0, 0, 0, 4, 4, 9])
        groups = [(labels == label).nonzero(as_tuple=True)[0] for label in labels.unique()]
        generator = torch.Generator().manual_seed(42)
        first = _balanced_proxy_batch(groups, 3, generator)
        larger = _balanced_proxy_batch(groups, 6, generator)
        self.assertEqual(labels[first].unique().tolist(), [0, 4, 9])
        self.assertEqual(labels[larger].unique(return_counts=True)[1].tolist(), [3, 2, 1])
        self.assertEqual(len(larger.unique()), 6)

    def test_negative_harm_and_projection_match_full_upload(self):
        clean_snapshot = copy.deepcopy(self.clean.state_dict())
        base_snapshot = copy.deepcopy(self.base.state_dict())
        clean_update = flatten_param(calculate_update(self.clean, self.base))
        lr = 20.0
        adversary = self.adversary(tamp_lr=lr, tamp_lambda_data=0.0,
                                   tamp_lambda_feature=0.0, tamp_lambda_behavior=0.0)
        result = adversary.poison(self.base, self.clean, self.dataset,
                                  (self.images, self.labels), **self.context)

        expected_model = copy.deepcopy(self.clean).eval()
        F.cross_entropy(expected_model(self.images), self.labels).backward()
        with torch.no_grad():
            for parameter in expected_model.parameters():
                parameter.add_(parameter.grad, alpha=lr)
        unprojected = flatten_param(calculate_update(expected_model, self.base))
        self.assertGreater(unprojected.norm(), clean_update.norm())
        torch.testing.assert_close(result, unprojected * (clean_update.norm() / unprojected.norm()))
        self.assertLessEqual(result.norm().item(), clean_update.norm().item() + 1e-6)
        self.assertTrue(torch.isfinite(result).all())
        self.assertTrue(self.base.training and self.clean.training)
        for name, value in self.clean.state_dict().items():
            torch.testing.assert_close(value, clean_snapshot[name])
        for name, value in self.base.state_dict().items():
            torch.testing.assert_close(value, base_snapshot[name])

    def test_zero_radius_and_no_proxy_return_the_clean_update(self):
        adversary = self.adversary()
        with self.assertLogs(level='WARNING'):
            zero = adversary.poison(self.base, self.base, self.dataset,
                                    (self.images, self.labels), **self.context)
            no_proxy = adversary.poison(self.base, self.clean, self.dataset, None, **self.context)
        torch.testing.assert_close(zero, torch.zeros_like(zero))
        torch.testing.assert_close(no_proxy, flatten_param(calculate_update(self.clean, self.base)))

    def test_private_proxy_generation_and_cache_validation(self):
        images = torch.zeros(2, 3, 32, 32)
        labels = torch.tensor([2, 0])
        client = Client(1, [0, 1], [1, 0, 1], None)
        dataset = TensorDataset(images, labels)
        dataset.transform = None
        client.server = SimpleNamespace(syn_dataset=dataset, current_round=2)
        with patch.object(common_params, 'device', 'cpu'), patch.object(common_params, 'MIN_SAMPLES_THRESHOLD', 1), \
                patch.dict(RoCoFed_params, img_per_class=1, train_syn_epochs=1, dsa=False), TemporaryDirectory() as folder:
            rng_state = torch.random.get_rng_state()
            proxy_images, proxy_labels = client.synthesize_private_proxy(seed=42)
            self.assertTrue(torch.equal(torch.random.get_rng_state(), rng_state))
            self.assertIsNone(client.images_all)
            self.assertEqual(proxy_images.shape, (2, 3, 32, 32))
            self.assertEqual(proxy_labels.tolist(), [0, 2])
            self.assertTrue(torch.isfinite(proxy_images).all())

            directory = Path(folder)
            torch.save(proxy_images, directory / 'client_1_images.pt')
            torch.save(proxy_labels, directory / 'client_1_labels.pt')
            metadata = dict(client_id=1, round=24, seed=19491001, dataset='cifar10',
                            trainable_classes=[0, 2], data_shape=proxy_images.shape,
                            clean_synthesis=client._synthesis_identity((32, 32)))
            with (directory / 'client_1_meta.pkl').open('wb') as file:
                pickle.dump(metadata, file)
            reused = client.local_data_synthesis_reuse(private_source=directory)
            torch.testing.assert_close(reused, (proxy_images, proxy_labels))
            client.local_data = [0]
            with self.assertRaisesRegex(ValueError, 'client partition differs'):
                client.local_data_synthesis_reuse(private_source=directory)


if __name__ == '__main__':
    unittest.main()
