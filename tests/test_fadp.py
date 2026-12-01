"""CPU tests for the Stage-1 FADP module; no downloaded datasets required."""
import copy
import pathlib
import sys
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import torch
from torch import nn
from attacks.fadp import FADPAdversary
from param_managers.common_params import common_params
from param_managers.data_related_params import dataset_related_params
from models.backbones.resnet_cifar import ResNet18, ResNet34
from models.backbones.resnet_tinyimagenet import ResNet18_Tiny


class SmallProxy(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(nn.Flatten(), nn.Linear(12, 8), nn.BatchNorm1d(8), nn.ReLU())
        self.linear = nn.Linear(8, 4)

    def forward(self, x):
        return self.linear(self.encoder(x))


class FADPTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(42)
        self.config = dict(vars(common_params))
        self.classes = dataset_related_params.num_classes
        self.dataset_seed = dataset_related_params.seed
        # The archive's 2x2 crop/flip fixture relies on its default seed.
        # Keep that fixture deterministic without changing project defaults.
        dataset_related_params.seed = 302561
        dataset_related_params.num_classes = 4
        common_params.fadp_steps = 2
        common_params.fadp_microbatch_size = 2
        common_params.fadp_use_aug = False
        self.model = SmallProxy().train()
        self.images = torch.randn(5, 3, 2, 2)
        self.labels = torch.tensor([0, 0, 2, 2, 2])
        self.real = torch.randn(7, 3, 2, 2)
        self.indices = [[0, 1], [2, 3, 4], [5, 6], []]

    def tearDown(self):
        vars(common_params).update(self.config)
        dataset_related_params.num_classes = self.classes
        dataset_related_params.seed = self.dataset_seed

    def attack(self, model=None):
        attack = FADPAdversary([0])
        attack.begin_round(self.model if model is None else model, 2)
        return attack

    def test_input_and_model_immutable_missing_prototype(self):
        attack = self.attack()
        images, labels = self.images.clone(), self.labels.clone()
        state = copy.deepcopy(self.model.state_dict())
        rng = torch.random.get_rng_state().clone()
        out, y = attack.mod_data(self.images, self.labels, self.real, self.indices, 0)
        self.assertTrue(torch.equal(y, 3 - labels))
        self.assertTrue(torch.equal(self.images, images))
        self.assertTrue(torch.equal(self.labels, labels))
        self.assertEqual(out.shape, images.shape)
        self.assertEqual(out.dtype, images.dtype)
        self.assertFalse(out.requires_grad)
        self.assertTrue(torch.isfinite(out).all())
        self.assertFalse(torch.equal(out, images))
        self.assertTrue(self.model.training)
        self.assertTrue(all(p.requires_grad for p in self.model.parameters()))
        self.assertTrue(all(p.grad is None for p in attack.model.parameters()))
        self.assertTrue(all(torch.equal(v, self.model.state_dict()[k]) for k,v in state.items()))
        self.assertTrue(torch.equal(rng, torch.random.get_rng_state()))
        attack.end_round()
        self.assertIsNone(attack.model)

    def test_microbatch_equivalence(self):
        a = self.attack()
        x1,y1 = a.mod_data(self.images, self.labels, self.real, self.indices, 0)
        common_params.fadp_microbatch_size = 64
        b = self.attack()
        x2,y2 = b.mod_data(self.images, self.labels, self.real, self.indices, 0)
        torch.testing.assert_close(x1,x2,atol=2e-6,rtol=2e-5)
        self.assertTrue(torch.equal(y1,y2))

    def test_empty_and_fallback(self):
        attack = FADPAdversary([0])
        attack.begin_round(None, 1)
        out,y = attack.mod_data(self.images,self.labels,self.real,self.indices,0)
        self.assertTrue(torch.equal(out,self.images))
        self.assertTrue(torch.equal(y,3-self.labels))
        self.assertEqual(len(attack.mod_data(self.images[:0],self.labels[:0],self.real,self.indices,0)[1]),0)

    def test_odd_mapping(self):
        y = torch.arange(5)
        flipped = FADPAdversary._flip(y,5)
        self.assertTrue((flipped != y).all())
        self.assertEqual(len(flipped.unique()),5)

    def test_aug_and_no_prototypes(self):
        common_params.fadp_use_aug = True
        attack = self.attack()
        x,y = attack.mod_data(self.images,self.labels,self.real,[[],[],[],[]],0)
        self.assertTrue(torch.isfinite(x).all())
        self.assertFalse(torch.equal(x,self.images))

    def test_real_backbones(self):
        common_params.fadp_steps = 1
        common_params.fadp_microbatch_size = 2
        for ctor,sz,c in [(ResNet18,32,10),(ResNet34,32,20),(ResNet18_Tiny,64,50)]:
            with self.subTest(model=ctor.__name__):
                dataset_related_params.num_classes = c
                model = ctor(num_classes=c)
                a = self.attack(model)
                images = torch.randn(2,3,sz,sz)
                labels = torch.zeros(2,dtype=torch.long)
                real = torch.randn(2,3,sz,sz)
                indices = [[] for _ in range(c)]
                indices[c-1]=[0,1]
                out,y=a.mod_data(images,labels,real,indices,0)
                self.assertEqual(out.shape,images.shape)
                self.assertTrue(torch.isfinite(out).all())
                self.assertTrue((y==c-1).all())
                self.assertFalse(torch.equal(out,images))
                a.end_round()

if __name__ == '__main__':
    unittest.main()
