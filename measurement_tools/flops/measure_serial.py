"""One selected native Client-cost round on an observed exclusive physical GPU.

Opt-in independent wrapper: exact previous Client FLOPs/peak/energy boundaries.
The source project, old experiments, datasets and saved samples remain read-only.
"""
import argparse
import importlib.util
import json
import math
import os
from pathlib import Path
import sys
import time
import traceback

sys.dont_write_bytecode = True
from _flops_paths import TOOLS, REFERENCES, PRIOR_RESULTS, output_base, install_snapshot_compatibility, gpu_index
BASE = output_base('stage2_three_metrics')
FLOPS_SCRIPT = Path(__file__).resolve().with_name('flops_only.py')
spec = importlib.util.spec_from_file_location('previous_four_flops_cases', FLOPS_SCRIPT)
f = importlib.util.module_from_spec(spec)
spec.loader.exec_module(f)
prev, p = f.prev, f.p
f.BASE = p.BASE = BASE
GPU = gpu_index(1)
CASES = tuple((d, m) for d in ('cifar100', 'tinyimagenet') for m in ('multi_krum', 'FedLAW'))
THREAD_ENV = f.THREAD_ENV
CONTRACT = dict(f.CONTRACT,
    metrics=['client_flops', 'client_peak_allocated_gib', 'client_gpu_board_energy_kj'],
    physical_gpu=GPU, execution_order=[d+'/'+m for d, m in CASES],
    memory=prev.CONTRACT['memory'], energy=prev.CONTRACT['energy'],
    aggregation='Per round: sum FLOPs and resolved energy over actual native client calls; peak=max absolute per-call torch allocated peak, never sum peaks. FedLAW includes second-pass training and returned-loss evaluation.',
    execution_policy='Exact previous direct TorchDispatchMode counter; original operations execute once. CUDA synchronized at client-call boundaries for peak/energy; measurement overhead included. Native algorithm and evaluation unchanged.',
    resource_policy='One explicitly selected case on the requested GPU. Reject observed compute/graphics co-tenants; no queue, free-memory threshold or allocator cap. Never stop or manage external tasks.',
    isolation='NVML compute+graphics PID observation at admission, every20ms during worker, and client boundaries; foreign PID or monitor failure invalidates attempt. Observed exclusivity, not OS-enforced GPU reservation.',
    unmeasured=[],
    prior_flops_only_results='Previous parallel FLOPs are preserved and not used for memory/energy. New native executions measure all three metrics together; validate matching per-client FLOPs.',
)
f.CONTRACT = CONTRACT
prev.CONTRACT = CONTRACT


def read(path):
    return json.loads(path.read_text()) if path.exists() else None


class ThreeMetricMeter(prev.ClientMeter):
    def __init__(self, root, torch, guard, dataset, method):
        super().__init__(root, torch, guard)
        self.dataset, self.method = dataset, method

    def finish(self, server):
        result = super().finish(server)
        result.update(dataset=self.dataset, physical_gpu=GPU, contract=CONTRACT)
        result['by_kind'] = {
            kind: dict(flops=sum(r['flops'] for r in self.calls if r['kind']==kind),
                       calls=sum(r['kind']==kind for r in self.calls))
            for kind in sorted({r['kind'] for r in self.calls})}
        previous_root = PRIOR_RESULTS/'runs'/self.dataset/self.method
        previous = read(previous_root/'client_result.json')
        assert previous['status']=='complete'
        assert result['total']['flops']==previous['total']['flops']
        assert {cid:row['flops'] for cid,row in result['per_client'].items()} == {
            cid:row['flops'] for cid,row in previous['per_client'].items()}
        result.update(flops_match_previous_parallel_run=True,
            previous_flops_result=str(previous_root/'client_result.json'),
            previous_flops_result_sha256=p.sha(previous_root/'client_result.json'))
        return result


def worker(dataset, method):
    root = BASE/'runs'/dataset/method
    assert not root.exists()
    root.mkdir(parents=True)
    before, old_logs = p.fingerprint(), p.log_inventory()
    guard = None
    failure = None
    result = None
    try:
        nvml = p.Nvml(GPU)
        if nvml.processes():
            raise RuntimeError(f'Admission refused: GPU{GPU} is not empty; no shared energy measurement.')
        guard = p.ExclusiveGuard(nvml)
        source, work, ref = f.prepare(root, dataset, method)
        (root/'tmp').mkdir()
        os.environ.update(THREAD_ENV, CUDA_VISIBLE_DEVICES=str(GPU),
            ROCOFED_LOG_DIR=str(root/'logs'),
            PYTORCH_ALLOC_CONF='expandable_segments:True', TMPDIR=str(root/'tmp'),
            MPLCONFIGDIR=str(root/'cache/matplotlib'), XDG_CACHE_HOME=str(root/'cache'),
            TORCH_HOME=str(root/'cache/torch'), CUDA_CACHE_PATH=str(root/'cache/cuda'),
            TRITON_CACHE_DIR=str(root/'cache/triton'))
        os.chdir(work)
        sys.path[:0] = [str(source/'fl_recipe'), str(source)]
        sys.argv = ['stage2_client_three_metrics_serial']
        writes = p.install_write_audit(root)
        import random
        import numpy as np
        import torch
        import torch.utils.flop_counter as fc
        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
        torch.cuda.set_device(0)
        seed = ref['dataset_params']['seed']
        random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
        import fl_recipe as recipe
        from param_managers.common_params import common_params
        from param_managers.data_related_params import dataset_related_params
        from param_managers.client_params import client_params
        from param_managers.fedlaw_params import fedlaw_params
        assert vars(common_params)==dict(ref['common'], defense_method=method, device='cuda:0', device_ids='0')
        assert vars(dataset_related_params)==ref['dataset_params'] and client_params==ref['client']
        if method=='FedLAW':
            assert fedlaw_params==ref['fedlaw']
        nvml.energy()
        guard.require_clean()
        p.dump(root/'manifest.json', dict(dataset=dataset, defense=method, physical_gpu=GPU,
            pid=os.getpid(), start_ticks=Path('/proc/self/stat').read_text().split()[21],
            started=p.now(), source_project=str(p.PROJECT), source_snapshot=str(source),
            common=vars(common_params), dataset_params=vars(dataset_related_params),
            client=dict(client_params), fedlaw=fedlaw_params, executed_rounds=[1],
            gpu_name=torch.cuda.get_device_name(0), torch=torch.__version__, cuda=torch.version.cuda,
            flop_formula_sha256=p.sha(Path(fc.__file__)),
            original_client_meter_sha256=p.sha(f.PREVIOUS),
            previous_flops_wrapper_sha256=p.sha(FLOPS_SCRIPT), script_sha256=p.sha(Path(__file__)),
            reference_manifest=str(f.REFERENCES[dataset,method]), contract=CONTRACT,
            resource_environment=THREAD_ENV, allocator_limit=None))
        meter = ThreeMetricMeter(root, torch, guard, dataset, method)
        prev.install_hooks(recipe, meter)
        runner = recipe.FLRecipe()
        p.dump(root/'state.json', dict(status='running', phase='native_round1', dataset=dataset, defense=method))
        runner.fl_train()
        torch.cuda.synchronize()
        assert len(runner.results['test_err'])==len(runner.results['test_l'])==1
        guard.require_clean()
        result = meter.finish(runner.server)
        result.update(finished=p.now(),
            evaluation={k:float(v[0]) if math.isfinite(float(v[0])) else None for k,v in runner.results.items()},
            original_source_unchanged=before==p.fingerprint(),
            original_logs_unchanged=old_logs==p.log_inventory())
        assert result['original_source_unchanged'] and result['original_logs_unchanged']
        p.dump(root/'write_audit.json', dict(all_python_writes_inside_run_root=True, paths=sorted(writes)))
    except BaseException:
        failure = traceback.format_exc()
    finally:
        if guard is not None:
            try:
                isolation = guard.finish()
                p.dump(root/'isolation.json', isolation)
                if not isolation['valid']:
                    failure = (failure or '')+'\nForeign GPU PID or monitor error: reject measurements.'
            except BaseException:
                failure = (failure or '')+'\n'+traceback.format_exc()
    if failure:
        p.dump(root/'failure.json', dict(time=p.now(), error=failure))
        p.dump(root/'exit.json', dict(code=1, status='failed', finished=p.now()))
        print(failure, flush=True)
        return 1
    assert result is not None
    result['isolation_valid'] = True
    p.dump(root/'client_result.json', result)
    p.dump(root/'state.json', dict(status='complete', phase='complete', dataset=dataset,
        defense=method, total=result['total']))
    p.dump(root/'exit.json', dict(code=0, status='complete', finished=p.now()))
    print('[Complete]',dataset,method,json.dumps(result['total']),flush=True)
    return 0


def self_test():
    f.self_test()
    report = read(BASE/'preflight.json')
    report.update(serial_script_sha256=p.sha(Path(__file__)),
        previous_counter_unchanged=True,
        three_metric_implementation='Exact prior CIFAR10 ClientMeter.measure and same finish aggregation; only dataset labels/contracts generalized.',
        nvml_energy_read_available=None, nvml_checked=False)
    assert report['exact_sgd_loss_and_parameters_equal']
    p.dump(BASE/'preflight.json', report)
    print('[ThreeMetricPreflightPassed]',flush=True)






if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Measure all three Client metrics for one Stage2 case')
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--self-test', action='store_true')
    mode.add_argument('--worker', action='store_true')
    parser.add_argument('--dataset', choices=f.DATASETS)
    parser.add_argument('--method', choices=f.METHODS)
    parser.add_argument('--gpu', type=int, default=gpu_index(1))
    args = parser.parse_args()
    GPU = args.gpu
    CONTRACT['physical_gpu'] = GPU
    if args.self_test:
        self_test()
    else:
        if args.dataset is None or args.method is None:
            parser.error('--dataset and --method are required with --worker')
        raise SystemExit(worker(args.dataset, args.method))
