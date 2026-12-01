"""Location-only adapters for the original opt-in measurement programs.

No model/optimizer/counter/GPU admission policy is defined here. Historical
configuration and reference-FLOPs fixtures live beside these tools, while all
new run artifacts must remain outside the source project and old experiments.
"""
import ast
import json
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
TOOLS = HERE.parent
PROJECT = TOOLS.parent
REFERENCES = HERE/'references'
PRIOR_RESULTS = REFERENCES/'prior_flops'
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))
from _runtime import gpu_index

_LEGACY_OUTPUTS = (
    'rocofed_stage1_client_flops_20261125',
    'rocofed_stage2_client_cifar10_20261124',
    'rocofed_stage2_client_flops_cifar100_tiny_20261124',
    'rocofed_stage2_client_three_metrics_serial_20261124',
    'rocofed_fedlaw_client_energy_replay_20261125',
)


def output_base(case):
    root = Path(os.environ.get('ROCOFED_FLOPS_ROOT',
        str(Path.home()/'rocofed_flops_measurements'))).expanduser().resolve()
    protected = [PROJECT.resolve()] + [Path.home()/p for p in _LEGACY_OUTPUTS]
    for path in protected:
        path = path.resolve()
        if root == path or root.is_relative_to(path) or path.is_relative_to(root):
            raise ValueError(f'FLOPs output root overlaps protected source/history: {root}')
    base = root/case
    base.mkdir(parents=True, exist_ok=True)
    return base


def load_reference(path):
    """Relocate dataset storage only; keep the frozen scientific profile intact."""
    from utils.runtime_paths import dataset_root
    values = json.loads(Path(path).read_text())
    values['dataset_params']['dataset_path'] = str(dataset_root())
    return values


def install_snapshot_compatibility(meter):
    """Keep the original profile schema in disposable non-adaptive snapshots only.

The original tools assert complete equality with their frozen Nov-24/25
profiles. The live project subsequently added --tamp_* and --fadp_* options, including an
implicit store_true default. None of these tools runs TAMP or FADP. Remove only those
inactive argument declarations from each generated common_params.py; do not
touch the live project, training functions or any measured scientific value.
Other unknown new settings still fail the original strict equality assertions.
"""
    if getattr(meter, '_flops_snapshot_compatibility', False):
        return
    original_defaults = meter.defaults
    original_replace = meter.replace_defaults

    def defaults(path):
        values = original_defaults(path)
        if Path(path).name == 'common_params.py':
            values = {k: v for k, v in values.items() if not k.startswith(('tamp_', 'fadp_'))}
        return values

    def replace_defaults(path, overrides):
        path = Path(path)
        if path.name == 'common_params.py':
            # A programming error must never let this adapter edit the project.
            if path.resolve().is_relative_to(PROJECT.resolve()):
                raise ValueError('Snapshot compatibility refuses project source writes')
            if any(k.startswith(('tamp_', 'fadp_')) for k in overrides):
                raise ValueError('These frozen measurement profiles do not support TAMP/FADP')
            text = path.read_text()
            lines = text.splitlines(keepends=True)
            removed = []
            spans = []
            for node in ast.walk(ast.parse(text)):
                if not isinstance(node, ast.Expr) or not isinstance(node.value, ast.Call):
                    continue
                call = node.value
                if (isinstance(call.func, ast.Attribute) and call.func.attr == 'add_argument'
                        and call.args and isinstance(call.args[0], ast.Constant)
                        and isinstance(call.args[0].value, str)
                        and call.args[0].value.startswith(('--tamp_', '--fadp_'))):
                    removed.append(call.args[0].value)
                    spans.append((node.lineno - 1, node.end_lineno))
            for start, end in sorted(spans, reverse=True):
                lines[start:end] = []
            if removed:
                updated = ''.join(lines)
                ast.parse(updated)
                path.write_text(updated)
                root = path.parent.parent.parent
                meter.dump(root/'inactive_tamp_cli_compatibility.json', dict(
                    scope='generated non-adaptive measurement snapshot only',
                    removed_inactive_arguments=sorted(removed),
                    source_project_unchanged=True,
                    scientific_settings='Original frozen profile, counter and hooks unchanged'))
        return original_replace(path, overrides)

    meter.defaults = defaults
    meter.replace_defaults = replace_defaults
    meter._flops_snapshot_compatibility = True
