"""Exercise the entrypoint's logging setup without importing the training loop."""
import ast
import io
import logging
import os
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch

PROJECT = Path(__file__).resolve().parents[1]
RECIPE = PROJECT / 'fl_recipe/fl_recipe.py'


def setup_tree():
    body = ast.parse(RECIPE.read_text()).body
    start = next(i for i, node in enumerate(body) if isinstance(node, ast.Assign)
                 and any(isinstance(t, ast.Name) and t.id == 'log_dir' for t in node.targets))
    end = next(i for i, node in enumerate(body[start:], start)
               if isinstance(node, ast.FunctionDef) and node.name == 'log_params_content')
    return ast.Module(body=body[start:end], type_ignores=[])


class LoggingConfigurationTests(unittest.TestCase):
    def configure(self, environment, stage=2):
        namespace = dict(os=os, logging=logging,
            common_params=SimpleNamespace(stage_num=stage, data_attack_method='Static_LabFlp',
                                         model_attack_method='min_max', defense_method='RoCoFed'),
            RoCoFed_params={'train_syn_epochs': 500})
        with patch.dict(os.environ, environment, clear=True), patch.object(logging, 'basicConfig') as config:
            exec(compile(setup_tree(), str(RECIPE), 'exec'), namespace)
        return namespace, config.call_args.kwargs

    def test_unconfigured_path_logs_to_terminal(self):
        state, settings = self.configure({})
        self.assertEqual(state['log_dir'], '')
        self.assertIsNone(state['log_filepath'])
        self.assertNotIn('filename', settings)

    def test_blank_path_does_not_create_file(self):
        state, settings = self.configure({'ROCOFED_LOG_DIR': '   '})
        self.assertIsNone(state['log_filepath'])
        self.assertNotIn('filename', settings)

    def test_explicit_path_and_stage2_name(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / 'selected'
            state, settings = self.configure({'ROCOFED_LOG_DIR': str(path)})
            self.assertTrue(path.is_dir())
            expected = path / 'syn_epochs500 min_max_VS_RoCoFed.log'
            self.assertEqual(Path(state['log_filepath']), expected)
            self.assertEqual(settings['filename'], str(expected))
            self.assertEqual(settings['filemode'], 'w')

    def test_stage1_filename_preserved(self):
        with tempfile.TemporaryDirectory() as temporary:
            state, _ = self.configure({'ROCOFED_LOG_DIR': temporary}, stage=1)
            self.assertEqual(Path(state['log_filepath']).name, 'Static_LabFlp_VS_RoCoFed.log')

    def test_no_default_historical_directory(self):
        text = ast.unparse(setup_tree())
        self.assertNotIn('experiment_runs', text)
        self.assertNotIn('stage1performance', text)

    def test_all_measurement_environment_setups_use_isolated_log_path(self):
        for relative, expected_count in {
            'measurement_tools/stage1_overhead.py': 1,
            'measurement_tools/stage2_overhead.py': 2,
            'measurement_tools/flops/flops_only.py': 1,
            'measurement_tools/flops/measure_serial.py': 1,
        }.items():
            tree = ast.parse((PROJECT / relative).read_text())
            values = [keyword.value for node in ast.walk(tree) if isinstance(node, ast.Call)
                      for keyword in node.keywords if keyword.arg == 'ROCOFED_LOG_DIR']
            self.assertEqual(len(values), expected_count, relative)
            self.assertTrue(all(ast.unparse(value) == "str(root / 'logs')" for value in values), relative)

    def test_real_logging_writes_only_to_selected_directory(self):
        root_logger = logging.getLogger()
        old_handlers, old_level = root_logger.handlers[:], root_logger.level
        root_logger.handlers = []
        try:
            with tempfile.TemporaryDirectory() as temporary:
                namespace = dict(os=os, logging=logging,
                    common_params=SimpleNamespace(stage_num=2, data_attack_method='Static_LabFlp',
                        model_attack_method='min_max', defense_method='RoCoFed'),
                    RoCoFed_params={'train_syn_epochs': 500})
                with patch.dict(os.environ, {'ROCOFED_LOG_DIR': temporary}, clear=True):
                    exec(compile(setup_tree(), str(RECIPE), 'exec'), namespace)
                    logging.info('logging-path-check')
                for handler in root_logger.handlers:
                    handler.flush()
                text = Path(namespace['log_filepath']).read_text()
                self.assertIn('logging-path-check', text)
                for handler in root_logger.handlers:
                    handler.close()
                root_logger.handlers = []
        finally:
            for handler in root_logger.handlers:
                handler.close()
            root_logger.handlers = old_handlers
            root_logger.setLevel(old_level)


if __name__ == '__main__':
    unittest.main()
