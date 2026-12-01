"""FADP integration/differential tests. Never imports the logging FL entrypoint."""
import ast
import copy
import hashlib
import importlib.util
import os
from pathlib import Path
import random
import sys
from types import SimpleNamespace
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from torch import nn
from attacks.fadp import FADPAdversary
from param_managers.common_params import common_params
from param_managers.data_related_params import dataset_related_params

PROJECT = Path(__file__).resolve().parents[1]
REFERENCE = Path(os.environ['ROCOFED_FADP_REFERENCE_ROOT']) if os.environ.get('ROCOFED_FADP_REFERENCE_ROOT') else None
BEFORE = Path(os.environ['ROCOFED_FADP_BEFORE_ROOT']) if os.environ.get('ROCOFED_FADP_BEFORE_ROOT') else None


def function(path, name):
    return next(n for n in ast.walk(ast.parse(path.read_text()))
                if isinstance(n, ast.FunctionDef) and n.name == name)


def stage1(path):
    fn = function(path, 'fl_train')
    return next(n for n in ast.walk(fn) if isinstance(n, ast.If)
                and ast.unparse(n.test) == 'common_params.stage_num == 1').body


def tree_text(nodes):
    return ast.dump(ast.Module(body=copy.deepcopy(nodes), type_ignores=[]),
                    include_attributes=False)


class RemoveFADP(ast.NodeTransformer):
    def visit_If(self, node):
        if any(isinstance(n, ast.Constant) and n.value == 'FADP'
               for n in ast.walk(node.test)):
            return [self.visit(n) for n in node.orelse]
        return self.generic_visit(node)


class Proxy(nn.Module):
    def __init__(self, classes):
        super().__init__()
        self.encoder = nn.Sequential(nn.Flatten(), nn.Linear(12, 7), nn.Tanh())
        self.linear = nn.Linear(7, classes)

    def forward(self, images):
        return self.linear(self.encoder(images))


class FADPIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.common = dict(vars(common_params))
        self.dataset = dict(vars(dataset_related_params))
        torch.set_num_threads(1)
        common_params.fadp_steps = 3
        common_params.fadp_microbatch_size = 2
        common_params.fadp_proto_cap_per_class = 3
        common_params.device = 'cpu'

    def tearDown(self):
        vars(common_params).clear()
        vars(common_params).update(self.common)
        vars(dataset_related_params).clear()
        vars(dataset_related_params).update(self.dataset)

    def test_fadp_source_identity(self):
        source = PROJECT/'attacks/fadp.py'
        if REFERENCE:
            self.assertEqual(source.read_bytes(), (REFERENCE/'source/attacks/fadp.py').read_bytes())
        else:
            manifest = __import__('json').loads((PROJECT/'attacks/fadp_integration_manifest.json').read_text())
            self.assertEqual(hashlib.sha256(source.read_bytes()).hexdigest(), manifest['fadp_module_sha256'])

    @unittest.skipUnless(REFERENCE, 'Original archive available for integration validation')
    def test_stage1_branch_ast_equals_archive(self):
        self.assertEqual(tree_text(stage1(PROJECT/'fl_recipe/fl_recipe.py')),
                         tree_text(stage1(REFERENCE/'source/fl_recipe/fl_recipe.py')))

    @unittest.skipUnless(BEFORE, 'Pre-integration source available for regression validation')
    def test_existing_branches_unchanged(self):
        for name in ('__init__', 'fl_train'):
            old = function(BEFORE/'fl_recipe/fl_recipe.py', name)
            new = RemoveFADP().visit(copy.deepcopy(function(PROJECT/'fl_recipe/fl_recipe.py', name)))
            self.assertEqual(ast.dump(old, include_attributes=False),
                             ast.dump(new, include_attributes=False), name)
        old = function(BEFORE/'agr_methods/RoCoFed.py', 'AT_SYN')
        new = RemoveFADP().visit(copy.deepcopy(function(PROJECT/'agr_methods/RoCoFed.py', 'AT_SYN')))
        self.assertEqual(ast.dump(old, include_attributes=False), ast.dump(new, include_attributes=False))
        old_class = next(n for n in ast.walk(ast.parse((BEFORE/'fl_recipe/fl_recipe.py').read_text()))
                         if isinstance(n, ast.ClassDef) and n.name == 'FLRecipe')
        current_class = next(n for n in ast.walk(ast.parse((PROJECT/'fl_recipe/fl_recipe.py').read_text()))
                             if isinstance(n, ast.ClassDef) and n.name == 'FLRecipe')
        old_other = [n for n in old_class.body if isinstance(n, ast.FunctionDef)
                     and n.name not in ('__init__', 'fl_train')]
        new_other = [n for n in current_class.body if isinstance(n, ast.FunctionDef)
                     and n.name not in ('__init__', 'fl_train')]
        self.assertEqual(tree_text(old_other), tree_text(new_other))

    @unittest.skipUnless(REFERENCE and BEFORE, 'Original/before parsers available')
    def test_fadp_parameters_and_existing_defaults(self):
        def arguments(path):
            result = {}
            for n in ast.walk(ast.parse(path.read_text())):
                if (isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
                        and n.func.attr == 'add_argument' and n.args
                        and isinstance(n.args[0], ast.Constant)):
                    result[n.args[0].value] = n
            return result
        current = arguments(PROJECT/'param_managers/common_params.py')
        original = arguments(REFERENCE/'source/param_managers/common_params.py')
        before = arguments(BEFORE/'param_managers/common_params.py')
        for key, node in original.items():
            if key.startswith('--fadp_'):
                self.assertEqual(ast.dump(node), ast.dump(current[key]))
        self.assertEqual(len([k for k in current if k.startswith('--fadp_')]), 7)
        for key, old in before.items():
            new = copy.deepcopy(current[key])
            if key == '--data_attack_method':
                choice = next(k.value for k in new.keywords if k.arg == 'choices')
                choice.elts = [v for v in choice.elts if not isinstance(v, ast.Constant) or v.value != 'FADP']
            self.assertEqual(ast.dump(old), ast.dump(new), key)

    def test_invalid_defense_guard_precedes_data_loading(self):
        node = copy.deepcopy(function(PROJECT/'fl_recipe/fl_recipe.py', '__init__'))
        class DataReached(Exception):
            pass
        def data():
            raise DataReached()
        scope = dict(common_params=SimpleNamespace(stage_num=1, defense_method='avg'),
            attack_method='FADP', DataProcessing=data,
            time=SimpleNamespace(time=lambda: 0))
        exec(compile(ast.fix_missing_locations(ast.Module(body=[node], type_ignores=[])),
                     'fadp_init_guard', 'exec'), scope)
        with self.assertRaisesRegex(ValueError, 'requires the RoCoFed'):
            scope['__init__'](SimpleNamespace())

    @unittest.skipUnless(REFERENCE, 'Original archive available for differential execution')
    def test_stage1_uploads_and_rng_equal_reference(self):
        spec = importlib.util.spec_from_file_location('fadp_archive_reference',
                                                     REFERENCE/'source/attacks/fadp.py')
        reference_module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(reference_module)
        cases = ((4, False, 1, False), (4, False, 2, False),
                 (4, True, 2, False), (5, True, 6, False),
                 (4, False, 2, True))
        for classes, augmented, round_id, fallback in cases:
            with self.subTest(classes=classes, augmented=augmented, round=round_id, fallback=fallback):
                dataset_related_params.num_classes = classes
                dataset_related_params.seed = 19491001
                common_params.fadp_use_aug = augmented
                with torch.random.fork_rng(devices=[]):
                    torch.manual_seed(123)
                    model = nn.Identity() if fallback else Proxy(classes)
                real = torch.linspace(-1, 1, 9*12).reshape(9, 3, 2, 2)
                images = torch.linspace(-.8, .8, 5*12).reshape(5, 3, 2, 2)
                labels = torch.tensor([0, 0, 2, 2, 2])
                indices = [[0, 1], [2, 3, 4], [5, 6], []] + ([[]] if classes == 5 else [])
                def run(klass, path):
                    events = []
                    class Tracked(klass):
                        def begin_round(self, net, rnd):
                            events.append(('begin', rnd))
                            return super().begin_round(net, rnd)
                        def end_round(self):
                            events.append(('end',))
                            return super().end_round()
                    adv = Tracked([1, 2])
                    clients = []
                    for cid in range(3):
                        class Client:
                            pass
                        client = Client()
                        client.images_all = real.clone()
                        client.indices_class = copy.deepcopy(indices)
                        client.images = images[:0].clone() if cid == 2 else images.clone()
                        client.labels = labels[:0].clone() if cid == 2 else labels.clone()
                        def synth(c=client, i=cid):
                            events.append(('synthesis', i))
                            return c.images, c.labels
                        client.local_data_synthesis = synth
                        clients.append(client)
                    server = SimpleNamespace(net=copy.deepcopy(model), clients=clients,
                        participants=[0, 1, 2], adversary_list=[1, 2], attack_rounds={2, 6},
                        RoCoFed=SimpleNamespace(syn_delta=5))
                    def aggregate():
                        self.assertIsNone(adv.model)
                        events.append(('aggregate',))
                    server.aggregate_condensed_data = aggregate
                    runner = SimpleNamespace(server=server, adversary=adv)
                    namespace = dict(common_params=common_params, attack_method='FADP',
                        copy=copy, torch=torch, logging=__import__('logging'),
                        Fore=SimpleNamespace(GREEN='', RED=''), Style=SimpleNamespace(RESET_ALL=''),
                        clean_cuda_memory=lambda: events.append(('clean_cuda_memory',)))
                    args = ast.arguments(posonlyargs=[], args=[ast.arg(arg='self'), ast.arg(arg='current_round')],
                                         vararg=None, kwonlyargs=[], kw_defaults=[], kwarg=None, defaults=[])
                    fn = ast.FunctionDef(name='run_stage1', args=args, body=copy.deepcopy(stage1(path)),
                                         decorator_list=[])
                    exec(compile(ast.fix_missing_locations(ast.Module(body=[fn], type_ignores=[])),
                                 'fadp_stage1_flow', 'exec'), namespace)
                    rng = torch.get_rng_state().clone()
                    py_rng, np_rng = random.getstate(), np.random.get_state()
                    namespace['run_stage1'](runner, round_id)
                    self.assertTrue(torch.equal(rng, torch.get_rng_state()))
                    self.assertEqual(py_rng, random.getstate())
                    self.assertTrue(np.array_equal(np_rng[1], np.random.get_state()[1]))
                    self.assertTrue(all(torch.equal(v, server.net.state_dict()[k])
                                        for k, v in model.state_dict().items()))
                    self.assertTrue(torch.equal(clients[1].images, images))
                    self.assertTrue(torch.equal(clients[1].labels, labels))
                    self.assertEqual(len(server.client_condensed_data_cache), 3)
                    return server.client_condensed_data_cache, events
                expected, old_events = run(reference_module.FADPAdversary,
                                          REFERENCE/'source/fl_recipe/fl_recipe.py')
                actual, new_events = run(FADPAdversary, PROJECT/'fl_recipe/fl_recipe.py')
                self.assertEqual(old_events, new_events)
                for a, b in zip(actual, expected):
                    self.assertTrue(all(torch.equal(x, y) for x, y in zip(a, b)))
                self.assertTrue(torch.equal(actual[1][2], labels))
                if round_id == 1:
                    self.assertTrue(torch.equal(actual[1][0], images))
                    self.assertTrue(torch.equal(actual[1][1], labels))
                else:
                    self.assertTrue(torch.equal(actual[1][1], FADPAdversary._flip(labels, classes)))


if __name__ == '__main__':
    unittest.main()
