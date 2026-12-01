"""CPU-only tests for location/resource selection, not scientific benchmarks."""
import ast
import importlib.util
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
sys.path.insert(0, str(PROJECT / 'measurement_tools'))
from utils import runtime_paths as paths
import _runtime as runtime


class RuntimePathTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.project_patch = patch.object(paths, 'PROJECT_ROOT', self.root)
        self.project_patch.start()
        self.environment_patch = patch.dict(os.environ, {}, clear=True)
        self.environment_patch.start()

    def tearDown(self):
        self.environment_patch.stop()
        self.project_patch.stop()
        self.temp.cleanup()

    def config(self, value):
        (self.root / '.rocofed.local.json').write_text(json.dumps(value))

    def test_default_is_relative_to_relocated_project(self):
        self.assertEqual(paths.dataset_root(), self.root / 'data')

    def test_local_relative_path(self):
        self.config({'data_root': 'external/data'})
        self.assertEqual(paths.dataset_root(), self.root / 'external/data')

    def test_environment_overrides_local_config(self):
        self.config({'data_root': 'ignored'})
        os.environ['ROCOFED_DATA_ROOT'] = 'chosen'
        self.assertEqual(paths.dataset_root(), self.root / 'chosen')

    def test_bad_local_config_is_not_silently_ignored(self):
        self.config([])
        with self.assertRaisesRegex(ValueError, 'JSON object'):
            paths.dataset_root()

    def test_blank_path_rejected(self):
        os.environ['ROCOFED_DATA_ROOT'] = ''
        with self.assertRaisesRegex(ValueError, 'nonempty'):
            paths.dataset_root()

    def test_missing_dataset_has_explicit_error(self):
        with self.assertRaisesRegex(FileNotFoundError, 'ROCOFED_DATA_ROOT'):
            paths.require_directory(self.root / 'missing', 'Dataset')

    def test_output_cannot_overlap_source(self):
        os.environ['ROCOFED_STAGE1_OUTPUT_ROOT'] = str(runtime.PROJECT / 'log')
        with self.assertRaisesRegex(ValueError, 'overlap'):
            runtime.output_root('stage1')

    def test_output_can_be_external(self):
        target = self.root / 'new-output'
        os.environ['ROCOFED_STAGE1_OUTPUT_ROOT'] = str(target)
        self.assertEqual(runtime.output_root('stage1'), target)

    def test_gpu_selection_not_limited_to_four_cards(self):
        os.environ['ROCOFED_MEASUREMENT_GPU'] = '7'
        self.assertEqual(runtime.gpu_index(), 7)
        self.assertEqual(runtime.require_gpu([{'gpu': 7}], 7), {'gpu': 7})

    def test_invalid_single_gpu_rejected(self):
        for value in ('-1', 'not-an-index', ''):
            os.environ['ROCOFED_MEASUREMENT_GPU'] = value
            with self.assertRaises(ValueError):
                runtime.gpu_index()

    def test_missing_gpu_has_explicit_error(self):
        with self.assertRaisesRegex(ValueError, 'detected GPUs'):
            runtime.require_gpu([{'gpu': 0}], 7)

    def test_checkpoint_environment_overrides_default(self):
        os.environ['ROCOFED_CIFAR100_CHECKPOINT_ROOT'] = 'paired_inputs'
        self.assertEqual(runtime.checkpoint_root('cifar100', '/unused'),
                         self.root / 'paired_inputs')

    def test_reference_relocation_preserves_scientific_fields_and_file(self):
        file = PROJECT / 'measurement_tools/flops/_flops_paths.py'
        spec = importlib.util.spec_from_file_location('portable_flops_paths', file)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        reference = PROJECT / 'measurement_tools/flops/references/stage1/cifar10.json'
        before = reference.read_bytes()
        original = json.loads(before)
        relocated = module.load_reference(reference)
        original['dataset_params']['dataset_path'] = str(paths.dataset_root())
        self.assertEqual(relocated, original)
        self.assertEqual(reference.read_bytes(), before)

    def test_no_child_interpreter_configuration(self):
        text = (PROJECT / 'measurement_tools/flops/_flops_paths.py').read_text()
        self.assertNotIn('ROCOFED_FLOPS_PYTHON', text)

    def test_historical_launchers_removed(self):
        for name in ('stage1_syn500_gpu01.py', 'stage1_tiny_gpu1_uncapped.py',
                     'stage1_tiny_gpu1_clr128.py', 'stage2_cifar100_gpu0.py',
                     'stage2_gpu0_continue.py'):
            self.assertFalse((PROJECT / 'measurement_tools' / name).exists(), name)

    def test_measurement_tools_do_not_spawn_or_schedule_jobs(self):
        for file in (PROJECT / 'measurement_tools').rglob('*.py'):
            tree = ast.parse(file.read_text())
            for node in ast.walk(tree):
                if isinstance(node, ast.FunctionDef):
                    self.assertNotIn(node.name, {'suite', 'launch', 'start'}, str(file))
                if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                    self.assertNotEqual(node.func.attr, 'Popen', str(file))
                    if isinstance(node.func.value, ast.Name) and node.func.value.id == 'time':
                        self.assertNotEqual(node.func.attr, 'sleep', str(file))

    def test_measurement_tools_do_not_enforce_fixed_memory_or_disk_limits(self):
        for file in (PROJECT / 'measurement_tools').rglob('*.py'):
            tree = ast.parse(file.read_text())
            for node in ast.walk(tree):
                if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                    self.assertNotIn(node.func.attr,
                        {'set_per_process_memory_fraction', 'disk_usage'}, str(file))
                if isinstance(node, ast.Compare):
                    self.assertNotIn('free_mib', ast.unparse(node), str(file))

    def test_cifar100_server_profile_is_in_the_single_run_entrypoint(self):
        tree = ast.parse((PROJECT / 'measurement_tools/stage2_overhead.py').read_text())
        profiles = next(n.value for n in tree.body if isinstance(n, ast.Assign)
                        and any(isinstance(t, ast.Name) and t.id == 'PROFILES' for t in n.targets))
        self.assertIn('cifar100', [n.value for n in profiles.keys])


if __name__ == '__main__':
    unittest.main()
