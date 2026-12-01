import ast
import hashlib
import json
import logging
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import time
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import torch
from attacks.tamp_proxy_cache import PrivateProxyCache


class PrivateCacheTests(unittest.TestCase):
    def setUp(self):
        self.temp=TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name)
        self.checkpoint=self.root/'cifar10/IPC_10/round_24/global_model/model.pt'
        self.checkpoint.parent.mkdir(parents=True);self.checkpoint.write_bytes(b'checkpoint')
        self.cache=self.root/'tamp_private_proxies';self.directory=self.cache/'cifar10'
        self.directory.mkdir(parents=True)
        self.manifest=dict(kind='pre-poisoning_private_client_condensation',source_run='run-a',
            ipc=10,train_syn_epochs=500,datasets={'cifar10':dict(seed=19491001,n_clients=250,
                checkpoint_round=24,malicious_ids=[1,140],selected_rounds={'1':24},missing_client_ids=[140])},files=[])
        for suffix in ('images.pt','labels.pt','meta.pkl'):
            f=self.directory/f'client_1_{suffix}';f.write_bytes(suffix.encode())
            self.manifest['files'].append(dict(dataset='cifar10',client_id=1,source_round=24,
                relative=f'cifar10/{f.name}',bytes=f.stat().st_size,
                sha256=hashlib.sha256(f.read_bytes()).hexdigest()))
        (self.root/'transfer_manifest.json').write_text(json.dumps(dict(source_run='run-a',files=[
            dict(relative=self.checkpoint.relative_to(self.root).as_posix(),kind='global_model',dataset='cifar10',round=24)])))
        self.save_manifest()
        self.pair=(torch.zeros(2,3,32,32),torch.tensor([0,1]))

    def save_manifest(self):
        (self.cache/'proxy_manifest.json').write_text(json.dumps(self.manifest))

    def provider(self,directory=None):
        return PrivateProxyCache(directory,checkpoint=self.checkpoint,dataset='cifar10',
            seed=19491001,n_clients=250,ipc=10)

    def client(self,cid):
        return SimpleNamespace(_id=cid,local_data_synthesis_reuse=Mock(return_value=self.pair),
            synthesize_private_proxy=Mock(return_value=self.pair))

    def test_auto_discovers_only_matching_checkpoint_cache(self):
        cache=self.provider();client=self.client(1)
        self.assertEqual(cache.directory,self.directory)
        self.assertIs(cache.load(client),self.pair)
        client.local_data_synthesis_reuse.assert_called_once_with(private_source=self.directory)
        client.synthesize_private_proxy.assert_not_called()

    def test_explicit_dataset_directory_and_root_both_work(self):
        self.assertEqual(self.provider(self.cache).directory,self.directory)
        self.assertEqual(self.provider(self.directory).directory,self.directory)

    def test_true_declared_miss_returns_none(self):
        client=self.client(140)
        self.assertIsNone(self.provider().load(client))
        client.local_data_synthesis_reuse.assert_not_called()

    def test_partial_or_corrupt_declared_cache_never_falls_back(self):
        path=self.directory/'client_1_labels.pt';original=path.read_bytes()
        path.unlink()
        with self.assertRaisesRegex(ValueError,'incomplete'):self.provider().load(self.client(1))
        path.write_bytes(original+b'corrupt')
        with self.assertRaisesRegex(ValueError,'hash validation'):self.provider().load(self.client(1))

    def test_cross_run_and_checkpoint_mismatch_rejected(self):
        self.manifest['source_run']='run-b';self.save_manifest()
        with self.assertRaisesRegex(ValueError,'another Stage1 run'):self.provider()
        self.manifest['source_run']='run-a';self.manifest['datasets']['cifar10']['checkpoint_round']=25
        self.save_manifest()
        with self.assertRaisesRegex(ValueError,'checkpoint boundary'):self.provider()

    def test_benign_client_cannot_read_private_attack_cache(self):
        with self.assertRaisesRegex(ValueError,'not an owner'):self.provider().load(self.client(2))

    def test_explicit_legacy_partial_is_an_error_not_a_cache_miss(self):
        directory=self.root/'legacy';directory.mkdir()
        (directory/'client_1_images.pt').write_bytes(b'images')
        cache=PrivateProxyCache(directory,dataset='cifar10',seed=19491001,n_clients=250,ipc=10)
        with self.assertRaisesRegex(ValueError,'incomplete'):cache.load(self.client(1))
        self.assertIsNone(cache.load(self.client(140)))

    def prepare_method(self):
        # Read the real method without importing fl_recipe (which creates logs).
        source=Path(__file__).resolve().parents[1]/'fl_recipe/fl_recipe.py'
        tree=ast.parse(source.read_text())
        cls=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='FLRecipe')
        method=next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name=='_prepare_tamp_proxy')
        namespace=dict(torch=torch,time=time,logging=logging,PrivateProxyCache=PrivateProxyCache,
            common_params=SimpleNamespace(tamp_proxy_dir=None,n_clients=250),
            dataset_related_params=SimpleNamespace(dataset='cifar10',seed=19491001),
            RoCoFed_params=dict(img_per_class=10))
        exec(compile(ast.fix_missing_locations(ast.Module(body=[method],type_ignores=[])),str(source),'exec'),namespace)
        return namespace['_prepare_tamp_proxy']

    def runner(self):
        return SimpleNamespace(tamp_proxies={},server=SimpleNamespace(net=SimpleNamespace(
            _tamp_stage1_checkpoint=str(self.checkpoint))))

    def test_real_prepare_reuses_stage1_instead_of_generating(self):
        method=self.prepare_method();runner=self.runner();client=self.client(1)
        self.assertIs(method(runner,client,torch.device('cpu')),self.pair)
        self.assertIs(method(runner,client,torch.device('cpu')),self.pair)
        client.local_data_synthesis_reuse.assert_called_once()
        client.synthesize_private_proxy.assert_not_called()

    def test_real_prepare_generates_true_miss_only_once(self):
        method=self.prepare_method();runner=self.runner();client=self.client(140)
        method(runner,client,torch.device('cpu'));method(runner,client,torch.device('cpu'))
        client.synthesize_private_proxy.assert_called_once_with(19491001+140)
        client.local_data_synthesis_reuse.assert_not_called()

    def test_real_prepare_does_not_hide_corruption_with_generation(self):
        (self.directory/'client_1_meta.pkl').unlink()
        client=self.client(1)
        with self.assertRaisesRegex(ValueError,'incomplete'):
            self.prepare_method()(self.runner(),client,torch.device('cpu'))
        client.synthesize_private_proxy.assert_not_called()

    def load_function(self,attack):
        source=Path(__file__).resolve().parents[1]/'roles/role_utils.py'
        tree=ast.parse(source.read_text())
        function=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='load_global_net')
        namespace=dict(os=os,torch=torch,common_params=SimpleNamespace(model_attack_method=attack,
            data_attack_method='Static_LabFlp'),dataset_related_params=SimpleNamespace(
                dataset='cifar10',seed=19491001,dirichlet_alpha=.5),RoCoFed_params=dict(train_syn_epochs=100))
        exec(compile(ast.fix_missing_locations(ast.Module(body=[function],type_ignores=[])),str(source),'exec'),namespace)
        return namespace['load_global_net']

    def check_model_load(self,attack):
        model=torch.nn.Linear(2,2)
        state={key:torch.ones_like(value) for key,value in model.state_dict().items()}
        with patch('os.path.exists',return_value=True),patch('torch.load',return_value=state):
            loaded=self.load_function(attack)(model)
        self.assertIs(loaded,model)
        self.assertEqual(list(model.state_dict()),list(state))
        for key,value in state.items():torch.testing.assert_close(model.state_dict()[key],value)
        return model

    def test_checkpoint_provenance_is_not_a_parameter_or_buffer(self):
        model=self.check_model_load('tamp')
        self.assertTrue(model._tamp_stage1_checkpoint.endswith('global_model_round_24.pt'))

    def test_non_tamp_loading_behavior_and_state_dict_unchanged(self):
        self.assertFalse(hasattr(self.check_model_load('min_max'),'_tamp_stage1_checkpoint'))


if __name__=='__main__':unittest.main()
