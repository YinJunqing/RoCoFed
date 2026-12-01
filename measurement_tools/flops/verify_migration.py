"""CPU-only equivalence checks; never starts a scientific experiment."""
import argparse
import ast
import copy
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import tempfile

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent


def canonical(node):
    # Python 3.12+ adds empty type_params; ast.dump also changed empty-field
    # formatting in 3.13. Ignore only that absent generic-parameter field.
    if isinstance(node, ast.AST):
        return [type(node).__name__, [[name, canonical(value)]
            for name, value in ast.iter_fields(node) if name != 'type_params']]
    if isinstance(node, list):
        return [canonical(value) for value in node]
    return node


def digest(node):
    return hashlib.sha256(json.dumps(canonical(node)).encode()).hexdigest()


def stable_statements(tree):
    path_names = {'BASE', 'PYTHON', 'TOOLS', 'OLD', 'REF_PATHS', 'METER', 'REFERENCE',
                  'PREVIOUS', 'REFERENCES', 'FLOPS_SCRIPT', 'OLD_RESULT'}
    items = []
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
            continue
        if isinstance(node, ast.ImportFrom) and node.module == '_flops_paths':
            continue
        if isinstance(node, ast.Expr) and isinstance(node.value, ast.Call):
            call = node.value
            if isinstance(call.func, ast.Name) and call.func.id == 'install_snapshot_compatibility':
                continue
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name)
                and t.id in path_names for t in node.targets):
            continue
        items.append(canonical(node))
    return items


def numeric_checks():
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
    import torch
    torch.set_num_threads(1)
    modules = []
    for name in ('measure_stage1_flops', 'measure_clients'):
        spec = importlib.util.spec_from_file_location('verify_'+name, HERE/(name+'.py'))
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        modules.append(mod)
    rows = []
    for module in modules:
        Counter = module.counter_class()
        for input_gradient, expected in ((False, 96), (True, 144)):
            x = torch.ones(2, 4, requires_grad=input_gradient)
            weight = torch.ones(4, 3, requires_grad=True)
            with Counter() as counter:
                (x@weight).sum().backward()
            assert counter.total == expected
            rows.append(dict(counter=module.__name__, input_gradient=input_gradient,
                             flops=counter.total))
        torch.manual_seed(42)
        original = torch.nn.Sequential(torch.nn.Conv2d(3, 4, 3, padding=1),
            torch.nn.ReLU(), torch.nn.Flatten(), torch.nn.Linear(4*8*8, 3))
        observed = copy.deepcopy(original)
        x = torch.randn(2, 3, 8, 8)
        y = torch.tensor([0, 2])
        a = torch.optim.SGD(original.parameters(), lr=.01, momentum=.9, weight_decay=.0005)
        b = torch.optim.SGD(observed.parameters(), lr=.01, momentum=.9, weight_decay=.0005)
        loss = torch.nn.functional.cross_entropy(original(x), y)
        loss.backward()
        a.step()
        with Counter() as counter:
            loss2 = torch.nn.functional.cross_entropy(observed(x), y)
            loss2.backward()
            b.step()
        assert torch.equal(loss, loss2)
        assert all(torch.equal(v, observed.state_dict()[k]) for k, v in original.state_dict().items())
        assert counter.counts['aten.convolution'] > 0
        assert counter.counts['aten.convolution_backward'] > 0
        rows.append(dict(counter=module.__name__, conv_sgd_bitwise_equal=True,
                         flops=counter.total, uncounted_operators=dict(counter.uncounted)))
    assert not torch.cuda.is_initialized()
    return rows


def verify(numeric=False):
    manifest = json.loads((HERE/'migration_manifest.json').read_text())
    portability = manifest.get('portability', {})
    cleanup = manifest.get('measurement_cleanup', {})
    allowed_definition_changes = {
        'measure_stage1_flops.py': {'worker', 'suite'},
        'flops_only.py': {'prepare'},
    }
    allowed_cleanup_changes = {
        'measure_stage1_flops.py': {'worker'},
        'measure_clients.py': {'run_worker', 'self_test'},
        'flops_only.py': {'worker', 'self_test'},
        'measure_serial.py': {'worker', 'self_test'},
    }
    allowed_removals = {
        'measure_stage1_flops.py': {'suite'},
        'measure_clients.py': {'suite'},
        'flops_only.py': {'launch'},
        'measure_serial.py': {'suite', 'start'},
    }
    result = dict(status='passed', definitions={}, references={}, base_helpers={},
                  scientific_gpu_rounds_executed=0)
    for name, reference in manifest['scripts'].items():
        tree = ast.parse((HERE/name).read_text())
        actual = {n.name: digest(n) for n in tree.body
                  if isinstance(n, (ast.FunctionDef, ast.ClassDef))}
        relocated = portability.get('scripts', {}).get(name, {})
        updates = relocated.get('definitions', {})
        assert set(updates) <= allowed_definition_changes.get(name, set()), name
        expected_definitions = dict(reference['definitions'], **updates)
        cleaned = cleanup.get('scripts', {}).get(name, {})
        removed = set(cleaned.get('removed_definitions', []))
        changed = cleaned.get('definitions', {})
        assert removed <= allowed_removals.get(name, set()), name
        assert set(changed) <= allowed_cleanup_changes.get(name, set()), name
        for key in removed:
            expected_definitions.pop(key)
        expected_definitions.update(changed)
        assert actual == expected_definitions, name
        expected_top = relocated.get('top_level_ast_sha256', reference['preserved_top_level_ast_sha256'])
        expected_top = cleaned.get('top_level_ast_sha256', expected_top)
        assert hashlib.sha256(json.dumps(stable_statements(tree)).encode()).hexdigest() == expected_top, name
        # No imported old script path may survive the relocation.
        assert not any(token in (HERE/name).read_text() for token in (
            '/rocofed_stage1_client_flops_20261125',
            '/rocofed_stage2_client_cifar10_20261124',
            '/rocofed_stage2_client_flops_cifar100_tiny_20261124',
            '/rocofed_stage2_client_three_metrics_serial_20261124',
            '/rocofed_fedlaw_client_energy_replay_20261125'))
        result['definitions'][name] = len(actual)
    for name, expected in manifest['reference_files'].items():
        assert hashlib.sha256((HERE/name).read_bytes()).hexdigest() == expected, name
        result['references'][name] = 'passed'
    for name, expected in manifest['base_helpers'].items():
        expected = portability.get('base_helpers', {}).get(name, expected)
        expected = cleanup.get('base_helpers', {}).get(name, expected)
        assert hashlib.sha256((HERE.parent/name).read_bytes()).hexdigest() == expected, name
        result['base_helpers'][name] = 'verified'
    for name, expected in portability.get('additional_helpers', {}).items():
        expected = cleanup.get('additional_helpers', {}).get(name, expected)
        assert hashlib.sha256((HERE.parent/name).read_bytes()).hexdigest() == expected, name
        result['base_helpers'][name] = 'verified'
    if numeric:
        result['numeric_checks'] = numeric_checks()
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--numeric', action='store_true')
    parser.add_argument('--report', type=Path, required=True,
                        help='New JSON report path outside the source project')
    args = parser.parse_args()
    destination = args.report.expanduser().resolve()
    project = HERE.parent.parent.resolve()
    if destination.is_relative_to(project) or destination.exists():
        parser.error('Report must be a new file outside the project')
    destination.parent.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault('ROCOFED_FLOPS_ROOT', str(destination.parent/'tool_outputs'))
    result = verify(args.numeric)
    with destination.open('x') as output:
        json.dump(result, output, ensure_ascii=False, indent=2)
    print(json.dumps(result, ensure_ascii=False), flush=True)
