"""Four independent native Stage2 rounds; Client FLOPs only, sharing allowed.

Reuse the exact direct-dispatch counter and Client hook boundaries from the
validated CIFAR10 measurement. Never import old project algorithm snapshots.
Do not collect energy, phase runtime or peak-memory metrics.
"""
import argparse
import ast
import copy
import importlib.util
import json
import logging
import math
import os
from pathlib import Path
import sys
import time
import traceback

sys.dont_write_bytecode = True
from _flops_paths import TOOLS, REFERENCES, PRIOR_RESULTS, output_base, install_snapshot_compatibility, load_reference
BASE = output_base('stage2_flops_only')
PREVIOUS = Path(__file__).resolve().with_name('measure_clients.py')
spec = importlib.util.spec_from_file_location('validated_client_meter', PREVIOUS)
prev = importlib.util.module_from_spec(spec)
spec.loader.exec_module(prev)
p = prev.p
p.BASE = BASE
METHODS = ('multi_krum', 'FedLAW')
DATASETS = ('cifar100', 'tinyimagenet')
REFERENCES = {(d, m): REFERENCES/'stage2'/f'{d}_{m}.json'
              for d in DATASETS for m in METHODS}

CASES = tuple((dataset, method) for dataset in DATASETS for method in METHODS)
THREAD_ENV = dict(OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1',
                  MKL_NUM_THREADS='1', NUMEXPR_NUM_THREADS='1',
                  VECLIB_MAXIMUM_THREADS='1', BLIS_NUM_THREADS='1')
CONTRACT = dict(
    stage=2, datasets=DATASETS, defenses=METHODS, executed_rounds=[1],
    model_attack='min_max', metrics=['client_flops'],
    flops=prev.CONTRACT['flops'],
    excluded_flop_operations=prev.CONTRACT['excluded_flop_operations'],
    client_scope=prev.CONTRACT['client_scope'],
    execution_policy='Reuse previous direct TorchDispatchMode counter; each original operator executes once; no decomposition, replay or extra training.',
    aggregation='Sum FLOPs over all actual native Client.local_train calls in one round plus FedLAW second-pass training and returned-loss evaluations; save per-client and per-kind breakdown. Do not invent malicious-client training.',
    resource_policy='One explicitly selected case on the requested GPU. Co-tenancy is allowed for operation counting. No fixed free-memory threshold, allocator cap or background launcher is applied. No energy or runtime comparison is reported.',
    unmeasured=['peak_memory', 'energy', 'phase_runtime'],
    scientific_configuration='Exact per-dataset/per-defense prior successful Stage2 manifest; original model, data split, one fixed seed, native local epochs/batch size/SGD/attack/aggregation/evaluation unchanged; execute round1 only while preserving total_rounds410 schedule.',
    isolation='Original project, previous logs, samples and results are read-only. All newly generated artifacts stay inside a new per-case root.',
)


def read(path):
    return json.loads(path.read_text()) if path.exists() else None


def key(dataset, method):
    return dataset + '/' + method


def prepare(root, dataset, method):
    refpath = REFERENCES[dataset, method]
    ref = load_reference(refpath)
    cfg = dict(p.PROFILES.get(dataset, {}))
    cfg.update(n_clients=ref['common']['n_clients'],
        n_participants=ref['common']['n_participants'],
        num_classes=ref['dataset_params']['num_classes'],
        seed=ref['dataset_params']['seed'],
        im_dim=tuple(ref['rocofed']['im_dim']),
        train_batch_size=ref['rocofed']['train_batch_size'],
        local_lr_decay=ref['rocofed']['local_lr_decay'],
        train_syn_epochs=ref['rocofed']['train_syn_epochs'])
    p.PROFILES[dataset] = cfg
    source, work, artifacts = prev.ORIGINAL_PREPARE(root, dataset, method)
    settings = {
        'common_params.py': dict(ref['common'], defense_method=method, device='cuda:0', device_ids='0'),
        'data_related_params.py': ref['dataset_params'],
        'client_params.py': ref['client'],
        'RoCoFed_params.py': dict(ref['rocofed'], im_dim=tuple(ref['rocofed']['im_dim'])),
        'fltrust_params.py': ref['fltrust'],
    }
    for name, values in settings.items():
        path = source/'param_managers'/name
        p.replace_defaults(path, values)
        assert json.loads(json.dumps(p.defaults(path))) == json.loads(json.dumps(values))
    # FedLAW dict is not an argparse configuration: verify, never rewrite it.
    fd_tree = ast.parse((source/'param_managers/fedlaw_params.py').read_text())
    fd = next(ast.literal_eval(n.value) for n in fd_tree.body if isinstance(n, ast.Assign)
              and any(isinstance(t, ast.Name) and t.id == 'fedlaw_params' for t in n.targets))
    if 'fedlaw' in ref:
        assert fd == ref['fedlaw'], (fd, ref['fedlaw'])
    snapshot = read(root/'snapshot.json')
    snapshot.update(client_flops_contract=CONTRACT,
        reference_manifest=str(refpath), reference_sha256=p.sha(refpath),
        previous_counter_script=str(PREVIOUS), previous_counter_sha256=p.sha(PREVIOUS))
    p.dump(root/'snapshot.json', snapshot)
    return source, work, ref


class FlopsOnlyMeter:
    def __init__(self, root, dataset, method):
        self.root, self.dataset, self.method = root, dataset, method
        self.Counter = prev.counter_class()
        self.calls = []
        self.probe_depth = 0
        self.loader_to_client = {}

    def measure(self, kind, cid, samples, operation):
        counter = self.Counter()
        with counter:
            value = operation()
        assert counter.total > 0
        row = dict(round=1, client_id=int(cid), kind=kind, data_samples=int(samples),
            flops=counter.total, counted_flops_by_operator=dict(counter.counts),
            uncounted_operator_calls=dict(counter.uncounted))
        self.calls.append(row)
        with (self.root/'client_calls.jsonl').open('a') as f:
            f.write(json.dumps(row)+'\n')
        p.dump(self.root/'progress.json', dict(status='running', phase='client',
            dataset=self.dataset, defense=self.method, completed_calls=len(self.calls),
            total_flops_so_far=sum(r['flops'] for r in self.calls), latest=row))
        logging.info('[ClientFLOPs] '+json.dumps(row))
        print('[ClientFLOPs]', self.dataset, self.method, kind, cid, counter.total, flush=True)
        return value

    def finish(self, server):
        expected = set(server.ben_client_ids)
        kinds = ('train', 'probe_train', 'probe_loss') if self.method == 'FedLAW' else ('train',)
        assert set(r['kind'] for r in self.calls) == set(kinds)
        for kind in kinds:
            rows = [r for r in self.calls if r['kind'] == kind]
            assert len(rows) == len(expected) and {r['client_id'] for r in rows} == expected
        def total(rows):
            n = sum(r['flops'] for r in rows)
            return dict(flops=n, gflops=n/1e9, tflops=n/1e12, call_count=len(rows))
        return dict(status='complete', dataset=self.dataset, defense=self.method, round=1,
            actual_client_ids=sorted(expected), distinct_executed_clients=len(expected),
            participated_clients=list(server.participants), malicious_participants=list(server.mal_client_ids),
            total=total(self.calls),
            by_kind={k: total([r for r in self.calls if r['kind'] == k]) for k in kinds},
            per_client={str(cid): total([r for r in self.calls if r['client_id'] == cid]) for cid in sorted(expected)},
            local_training_passes=sum(r['kind'] in ('train', 'probe_train') for r in self.calls),
            contract=CONTRACT)


def worker(dataset, method, gpu):
    root = BASE/'runs'/dataset/method
    assert not root.exists()
    root.mkdir(parents=True)
    before, logs_before = p.fingerprint(), p.log_inventory()
    try:
        source, work, ref = prepare(root, dataset, method)
        (root/'tmp').mkdir()
        os.environ.update(THREAD_ENV, CUDA_VISIBLE_DEVICES=str(gpu),
            ROCOFED_LOG_DIR=str(root/'logs'),
            PYTORCH_ALLOC_CONF='expandable_segments:True',
            TMPDIR=str(root/'tmp'), MPLCONFIGDIR=str(root/'cache/matplotlib'),
            XDG_CACHE_HOME=str(root/'cache'), TORCH_HOME=str(root/'cache/torch'),
            CUDA_CACHE_PATH=str(root/'cache/cuda'), TRITON_CACHE_DIR=str(root/'cache/triton'))
        os.chdir(work)
        sys.path[:0] = [str(source/'fl_recipe'), str(source)]
        sys.argv = ['stage2_client_flops_only']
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
        assert vars(common_params) == dict(ref['common'], defense_method=method, device='cuda:0', device_ids='0')
        assert vars(dataset_related_params) == ref['dataset_params']
        assert client_params == ref['client']
        if method == 'FedLAW':
            assert fedlaw_params == ref['fedlaw']
        p.dump(root/'manifest.json', dict(dataset=dataset, defense=method, physical_gpu=gpu,
            pid=os.getpid(), start_ticks=Path('/proc/self/stat').read_text().split()[21],
            started=p.now(), source_project=str(p.PROJECT), source_snapshot=str(source),
            common=vars(common_params), dataset_params=vars(dataset_related_params),
            client=dict(client_params), fedlaw=fedlaw_params,
            gpu_name=torch.cuda.get_device_name(0), torch=torch.__version__, cuda=torch.version.cuda,
            flop_formula_file=fc.__file__, flop_formula_sha256=p.sha(Path(fc.__file__)),
            previous_counter_sha256=p.sha(PREVIOUS), script_sha256=p.sha(Path(__file__)),
            reference=str(REFERENCES[dataset, method]), contract=CONTRACT,
            resource_environment=THREAD_ENV, allocator_limit=None))
        meter = FlopsOnlyMeter(root, dataset, method)
        prev.install_hooks(recipe, meter)
        runner = recipe.FLRecipe()
        p.dump(root/'progress.json', dict(status='running', phase='native_round1', dataset=dataset, defense=method))
        runner.fl_train()
        torch.cuda.synchronize()
        assert len(runner.results['test_err']) == len(runner.results['test_l']) == 1
        result = meter.finish(runner.server)
        result.update(finished=p.now(), physical_gpu=gpu,
            evaluation={k: float(v[0]) if math.isfinite(float(v[0])) else None for k, v in runner.results.items()},
            original_source_unchanged=before == p.fingerprint(),
            original_logs_unchanged=logs_before == p.log_inventory())
        assert result['original_source_unchanged'] and result['original_logs_unchanged']
        p.dump(root/'client_result.json', result)
        p.dump(root/'progress.json', dict(status='complete', phase='complete', dataset=dataset,
            defense=method, total=result['total'], completed_calls=len(meter.calls)))
        p.dump(root/'write_audit.json', dict(all_python_writes_inside_run_root=True, paths=sorted(writes)))
        p.dump(root/'exit.json', dict(code=0, status='complete', finished=p.now()))
        print('[Complete]', dataset, method, json.dumps(result['total']), flush=True)
    except BaseException:
        p.dump(root/'failure.json', dict(time=p.now(), error=traceback.format_exc()))
        p.dump(root/'exit.json', dict(code=1, status='failed', finished=p.now()))
        raise


def self_test():
    os.environ.update(THREAD_ENV, CUDA_VISIBLE_DEVICES='')
    import torch
    torch.set_num_threads(1)
    Counter = prev.counter_class()
    cases = []
    for input_grad, expected in ((False, 96), (True, 144)):
        x = torch.ones((2, 4), requires_grad=input_grad)
        w = torch.ones((4, 3), requires_grad=True)
        with Counter() as counter:
            (x @ w).sum().backward()
        assert counter.total == expected
        cases.append(dict(input_gradient=input_grad, flops=counter.total))
    model = torch.nn.Sequential(torch.nn.Conv2d(3, 4, 3, padding=1), torch.nn.ReLU(),
                                torch.nn.Flatten(), torch.nn.Linear(4*8*8, 3))
    other = copy.deepcopy(model)
    x = torch.randn(2, 3, 8, 8); y = torch.tensor([0, 2])
    for net, counted in ((model, False), (other, True)):
        optimizer = torch.optim.SGD(net.parameters(), lr=.01, momentum=.9, weight_decay=.0005)
        if counted:
            with Counter() as counter:
                loss = torch.nn.functional.cross_entropy(net(x), y); loss.backward(); optimizer.step()
        else:
            original_loss = torch.nn.functional.cross_entropy(net(x), y); original_loss.backward(); optimizer.step()
    assert torch.equal(original_loss, loss)
    assert all(torch.equal(v, other.state_dict()[k]) for k, v in model.state_dict().items())
    assert counter.counts['aten.convolution'] > 0 and counter.counts['aten.convolution_backward'] > 0
    for dataset, method in CASES:
        root = BASE/'config_checks'/dataset/method
        root.mkdir(parents=True)
        prepare(root, dataset, method)
    report = dict(status='passed', finished=p.now(), tests=cases,
        exact_sgd_loss_and_parameters_equal=True, previous_counter_sha256=p.sha(PREVIOUS),
        script_sha256=p.sha(Path(__file__)), references={key(d, m):p.sha(v) for (d,m),v in REFERENCES.items()},
        contract=CONTRACT)
    p.dump(BASE/'preflight.json', report)
    print('[PreflightPassed]', json.dumps(cases), flush=True)




if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Count FLOPs for one native Stage2 case')
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--self-test', action='store_true')
    mode.add_argument('--worker', action='store_true')
    parser.add_argument('--dataset', choices=DATASETS)
    parser.add_argument('--method', choices=METHODS)
    parser.add_argument('--gpu', type=int)
    args = parser.parse_args()
    if args.self_test:
        self_test()
    else:
        if args.dataset is None or args.method is None or args.gpu is None:
            parser.error('--dataset, --method and --gpu are required with --worker')
        worker(args.dataset, args.method, args.gpu)
