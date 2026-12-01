import copy
import unittest
from types import SimpleNamespace
import torch
from torch.utils.data import TensorDataset
from attacks.tamp import TAMPAdversary, _diagnostic_l2
from roles.role_utils import calculate_update,flatten_param


class TAMPNumericsTests(unittest.TestCase):
    def test_diagnostic_norm_does_not_overflow_float32_squares(self):
        tensor=torch.tensor([1e30,1e30])
        value=_diagnostic_l2([tensor])
        self.assertTrue(torch.isfinite(torch.tensor(value,dtype=torch.float64)))
        self.assertAlmostEqual(value/1e30,2**.5,places=5)

    def test_optional_step_budget_bounds_attack_and_keeps_original_upload_constraint(self):
        torch.manual_seed(42)
        base=torch.nn.Linear(3,2)
        clean=copy.deepcopy(base)
        with torch.no_grad():clean.weight.add_(.001)
        snapshot=copy.deepcopy(clean.state_dict())
        images=torch.full((4,3),1e6);labels=torch.tensor([0,1,0,1])
        dataset=TensorDataset(images,labels)
        config=SimpleNamespace(tamp_steps=5,tamp_real_batch_size=4,tamp_proxy_batch_size=4,
            tamp_lambda_data=0.,tamp_lambda_feature=0.,tamp_lambda_behavior=0.,
            tamp_lr=.01,tamp_step_budget_ratio=1.)
        result=TAMPAdversary([1],config).poison(base,clean,dataset,(images,labels),
            local_lr=.01,seed=42,client_id=1,round_number=1,num_classes=2)
        original=flatten_param(calculate_update(clean,base))
        self.assertTrue(torch.isfinite(result).all())
        self.assertLessEqual(result.norm().item(),original.norm().item()+1e-6)
        self.assertLessEqual((result-original).norm().item(),original.norm().item()+1e-6)
        for key,value in clean.state_dict().items():torch.testing.assert_close(value,snapshot[key])

    def test_invalid_budget_is_not_silently_accepted(self):
        config=SimpleNamespace(tamp_steps=5,tamp_real_batch_size=4,tamp_proxy_batch_size=4,
            tamp_lambda_data=1.,tamp_lambda_feature=1.,tamp_lambda_behavior=1.,
            tamp_lr=.01,tamp_step_budget_ratio=0.)
        with self.assertRaisesRegex(ValueError,'step budget ratio'):TAMPAdversary([1],config)


if __name__=='__main__':unittest.main()
