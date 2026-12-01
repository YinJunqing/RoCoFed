"""Opt-in Stage1 measurements of this project's algorithms, isolated outputs.

Fresh continuous rounds1-5; report round5, not an early CLR-only round.
Uses the shared NVML and write-audit utilities without a batch scheduler.
"""
import argparse
import ast
import importlib
import json
import logging
import math
import os
from pathlib import Path
import shutil
import sys
import time
import traceback

sys.dont_write_bytecode = True
import stage2_overhead as u

BASE = u.runtime.output_root('stage1')
PROFILES = {
    'cifar10': dict(n_clients=250, n_participants=50, num_classes=10,
        seed=19491001, im_dim=(32, 32), train_batch_size=32,
        local_lr_decay=0.99, train_syn_epochs=500, img_size=32),
    'cifar100': dict(n_clients=50, n_participants=50, num_classes=20,
        seed=302561, im_dim=(32, 32), train_batch_size=32,
        local_lr_decay=0.99, train_syn_epochs=500, img_size=32),
    'tinyimagenet': dict(n_clients=20, n_participants=20, num_classes=50,
        seed=19491001, im_dim=(64, 64), train_batch_size=16,
        local_lr_decay=0.98, train_syn_epochs=500, img_size=64),
}


def prepare(root, dataset):
    u.runtime.require_directory(u.DATA, 'Dataset')
    cfg = PROFILES[dataset]
    source, work = root/'source', root/'work'
    work.mkdir()
    for folder in u.FOLDERS:
        for p in u.code_files(u.PROJECT/folder):
            dest = source/p.relative_to(u.PROJECT)
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(p, dest)
    overrides = {
        'common_params.py': dict(n_clients=cfg['n_clients'], n_participants=cfg['n_participants'],
            device='cuda:0', device_ids='0', defense_method='RoCoFed',
            data_attack_method='Static_LabFlp', model_attack_method='none',
            attack_mode='fix_frequency', attack_frequency=1, stage_num=1,
            reuse_synthetic_data=False, reuse_global_model=False, Ablation_type='none'),
        'data_related_params.py': dict(dataset=dataset, num_classes=cfg['num_classes'],
            seed=cfg['seed'], dirichlet_alpha=0.5, dataset_path=str(u.DATA)),
        'RoCoFed_params.py': {k: cfg[k] for k in
            ('im_dim', 'train_batch_size', 'local_lr_decay', 'train_syn_epochs')},
        'clr_params.py': dict(img_size=cfg['img_size'],
            **({'batch_size': cfg['clr_batch_size']} if 'clr_batch_size' in cfg else {})),
    }
    changes = {}
    for name, values in overrides.items():
        path = source/'param_managers'/name
        before = u.defaults(path)
        u.replace_defaults(path, values)
        after = u.defaults(path)
        assert all(after[k] == v for k, v in values.items())
        assert all(after[k] == v for k, v in before.items() if k not in values)
        changes[name] = {k: dict(before=before[k], after=v) for k, v in values.items()
                         if before[k] != v}
    assert u.defaults(source/'param_managers/common_params.py')['total_rounds'] == 410
    assert u.defaults(source/'param_managers/RoCoFed_params.py')['syn_delta'] == 5
    assert u.defaults(source/'param_managers/RoCoFed_params.py')['server_epochs'] == 200
    recipe = source/'fl_recipe/fl_recipe.py'
    text = recipe.read_text()
    edits = {
        'for current_round in range(1, common_params.total_rounds + 1):':
            'for current_round in range(1, 6):',
        '                self.server.client_condensed_data_cache = []':
            '                self.server.client_condensed_data_cache = []\n'
            "                COST_METER.begin('client', current_round, self.server)",
        '                self.server.aggregate_condensed_data()':
            "                COST_METER.end('client')\n"
            "                COST_METER.begin('server', current_round, self.server)\n"
            '                self.server.aggregate_condensed_data()\n'
            "                COST_METER.end('server')",
        "            self.results['test_err'].append(test_err)":
            "            self.results['test_err'].append(test_err)\n"
            '            COST_METER.record_evaluation(self.server.current_round, test_err, test_l)',
    }
    for anchor, replacement in edits.items():
        assert text.count(anchor) == 1, (anchor, text.count(anchor))
        text = text.replace(anchor, replacement)
    ast.parse(text)
    recipe.write_text(text)
    u.dump(root/'snapshot.json', dict(project=str(u.PROJECT), source_fingerprint=u.fingerprint(),
        config_changes=changes, recipe_instrumentation=list(edits),
        policy='Pure project source snapshot; only dataset/test configuration and measurement hooks. '
               'No imported old-project algorithms, no reused samples/models, no epoch or data reduction.'))
    return source, work


def configure_environment(root, source, work, cpu_only=False, gpu=0):
    os.chdir(work)
    os.environ.update(CUDA_VISIBLE_DEVICES='' if cpu_only else str(gpu),
        ROCOFED_LOG_DIR=str(root/'logs'),
        PYTORCH_ALLOC_CONF='expandable_segments:True',
        TMPDIR=str(root/'tmp'), MPLCONFIGDIR=str(root/'cache/matplotlib'),
        XDG_CACHE_HOME=str(root/'cache'), TORCH_HOME=str(root/'cache/torch'),
        CUDA_CACHE_PATH=str(root/'cache/cuda'), TRITON_CACHE_DIR=str(root/'cache/triton'))
    (root/'tmp').mkdir()
    sys.path[:0] = [str(source/'fl_recipe'), str(source)]
    sys.argv = ['stage1_independent_overhead']


def finite(value):
    value = float(value)
    return value if math.isfinite(value) else None


class CostMeter:
    def __init__(self, torch, nvml, guard, root):
        self.torch, self.nvml, self.guard, self.root = torch, nvml, guard, root
        self.rounds, self.details, self.evaluations, self.server_training = {}, {}, [], []
        self.round_id, self.phase, self.client_count = 0, None, 0
        self.wall_start = time.perf_counter()

    def save(self, status='running', error=None):
        u.dump(self.root/'metrics.json', dict(status=status, updated=u.now(),
            wall_elapsed_s=time.perf_counter()-self.wall_start,
            current_round=self.round_id, current_phase=self.phase,
            phases=self.rounds.get(str(self.round_id), {}), rounds=self.rounds,
            round_details=self.details, server_global_training=self.server_training,
            completed_phase_rounds=[int(r) for r, v in self.rounds.items()
                                    if set(v) == {'client', 'server'}],
            evaluated_rounds=[v['round'] for v in self.evaluations],
            completed_full_rounds=[v['round'] for v in self.evaluations
                if set(self.rounds.get(str(v['round']), {})) == {'client', 'server'}],
            client_measurement_count=self.client_count, error=error,
            isolation_valid_so_far=not self.guard.foreign and not self.guard.errors))

    def begin(self, phase, rnd, server):
        assert self.phase is None and phase in ('client', 'server')
        self.guard.require_clean()
        if phase == 'client':
            assert rnd in server.attack_rounds and len(server.mal_client_ids) > 0
            self.details[str(rnd)] = dict(participants=list(server.participants),
                malicious_ids=list(server.mal_client_ids),
                participant_data_size=int(server.participant_data_size), attack_active=True)
        self.round_id = int(rnd)
        self.guard.phase = f'round{rnd}_{phase}'
        self.torch.cuda.synchronize()
        self.torch.cuda.reset_peak_memory_stats()
        self.baseline = self.torch.cuda.memory_allocated()
        self.e0 = self.nvml.energy()
        self.t0 = time.perf_counter()
        self.phase = phase
        print(f'[PhaseBegin] round={rnd} phase={phase}', flush=True)
        self.save()

    def end(self, phase):
        assert self.phase == phase
        self.torch.cuda.synchronize()
        duration = time.perf_counter()-self.t0
        e1 = self.nvml.energy()
        assert e1 >= self.e0
        peak = self.torch.cuda.max_memory_allocated()
        result = dict(round=self.round_id, phase=phase, runtime_s=duration,
            peak_allocated_gib=peak/2**30,
            peak_reserved_gib=self.torch.cuda.max_memory_reserved()/2**30,
            baseline_allocated_gib=self.baseline/2**30,
            peak_increment_gib=(peak-self.baseline)/2**30,
            energy_counter_start_mj=self.e0, energy_counter_end_mj=e1,
            raw_gpu_board_energy_j=(e1-self.e0)/1000,
            gpu_board_energy_j=(e1-self.e0)/1000 if e1 > self.e0 else None,
            gpu_board_energy_kj=(e1-self.e0)/1e6 if e1 > self.e0 else None,
            energy_counter_unresolved=(e1 == self.e0))
        self.rounds.setdefault(str(self.round_id), {})[phase] = result
        self.phase = None
        self.guard.phase = 'between_phases_or_evaluation'
        self.save()
        self.guard.require_clean()
        line = '[Stage1Overhead] '+json.dumps(result)
        logging.info(line)
        print(line, flush=True)

    def record_evaluation(self, rnd, err, loss):
        assert rnd == self.round_id
        self.guard.require_clean()
        self.evaluations.append(dict(round=int(rnd), test_err=finite(err), test_l=finite(loss),
            raw_test_err=repr(float(err)), raw_test_l=repr(float(loss))))
        u.dump(self.root/'evaluation.json', dict(rounds=self.evaluations,
            test_err=[r['test_err'] for r in self.evaluations],
            test_l=[r['test_l'] for r in self.evaluations],
            nonfinite_serialization='JSON null with original float repr; training results not modified.'))
        self.save()


def attach_progress(recipe, meter, params):
    original_synthesis = recipe.Client.local_data_synthesis

    def measured_synthesis(client):
        meter.guard.require_clean()
        assert meter.phase == 'client'
        meter.torch.cuda.synchronize()
        start = time.perf_counter()
        e0 = meter.nvml.energy()
        result = original_synthesis(client)
        meter.torch.cuda.synchronize()
        duration = time.perf_counter()-start
        e1 = meter.nvml.energy()
        assert e1 >= e0
        item = dict(round=int(client.server.current_round), client_id=int(client._id),
            runtime_s=duration, gpu_board_energy_j=(e1-e0)/1000,
            synthetic_sample_count=len(result[1]))
        meter.client_count += 1
        with (meter.root/'client_progress.jsonl').open('a') as out:
            out.write(json.dumps(item)+'\n')
        print('[ClientMeasured] '+json.dumps(item), flush=True)
        meter.guard.require_clean()
        return result

    recipe.Client.local_data_synthesis = measured_synthesis
    algorithm = importlib.import_module('agr_methods.RoCoFed')
    original_train = algorithm.train_syn_model

    def measured_training(net, data, current_round):
        assert meter.phase == 'server'
        meter.guard.require_clean()
        record = dict(fl_round=meter.round_id, training_schedule_round=int(current_round),
            epochs=params['server_epochs'], samples=len(data[1]), started=True, completed=False)
        meter.server_training.append(record)
        meter.save()
        print('[GlobalTrainBegin] '+json.dumps(record), flush=True)
        value = original_train(net, data, current_round)
        meter.torch.cuda.synchronize()
        record['completed'] = True
        meter.save()
        print('[GlobalTrainComplete] '+json.dumps(record), flush=True)
        meter.guard.require_clean()
        return value

    algorithm.train_syn_model = measured_training


def run_one(root, dataset, gpu=0):
    u.runtime.require_gpu(u.gpu_snapshot(), gpu)
    root.mkdir()
    before, logs_before = u.fingerprint(), u.log_inventory()
    u.dump(root/'original_fingerprint_before.json', before)
    u.dump(root/'original_log_inventory_before.json', logs_before)
    nvml = u.Nvml(gpu)
    if nvml.processes():
        raise RuntimeError(f'Admission refused: GPU{gpu} has another compute or graphics process')
    guard = u.ExclusiveGuard(nvml)
    meter, writes, pending_result = None, None, None
    success, error = False, None
    try:
        source, work = prepare(root, dataset)
        configure_environment(root, source, work, gpu=gpu)
        writes = u.install_write_audit(root)
        import random
        import numpy as np
        import torch
        torch.cuda.set_device(0)
        torch.cuda.synchronize()
        allocator_fraction_observed = torch.cuda.get_per_process_memory_fraction(0)
        assert torch.cuda.device_count() == 1
        assert any(row['pid'] == os.getpid() for row in nvml.processes()), 'CUDA/NVML physical GPU mapping mismatch'
        seed = PROFILES[dataset]['seed']
        random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
        import fl_recipe as recipe
        from param_managers.common_params import common_params
        from param_managers.data_related_params import dataset_related_params
        from param_managers.RoCoFed_params import RoCoFed_params
        from param_managers.client_params import client_params
        from param_managers.clr_params import hyper_params
        assert common_params.total_rounds == 410 and common_params.stage_num == 1
        assert RoCoFed_params['server_epochs'] == 200 and hyper_params['epochs'] == 30
        nvml.energy()
        guard.require_clean()
        u.dump(root/'manifest.json', dict(dataset=dataset, defense='RoCoFed',
            data_attack='Static_LabFlp', model_attack='none', started=u.now(),
            pid=os.getpid(), physical_gpu=gpu, gpu_name=torch.cuda.get_device_name(0),
            cuda_visible_devices=os.environ['CUDA_VISIBLE_DEVICES'], logical_device='cuda:0',
            python=sys.executable, torch=torch.__version__, cuda=torch.version.cuda,
            common_params=vars(common_params), dataset_params=vars(dataset_related_params),
            RoCoFed_params=RoCoFed_params.copy(), CLR_params=hyper_params.copy(), client_params=client_params.copy(),
            test_profile=PROFILES[dataset].copy(),
            clr_batch_override_authorized='clr_batch_size' in PROFILES[dataset],
            source_project=str(u.PROJECT), isolated_run_root=str(root),
            executed_rounds=[1,2,3,4,5], reporting_round=5, original_total_rounds_for_schedule=410,
            client_scope='All participating clients synthesis, poisoning, and original I/O; not per-client average. '
                         'Starts after clearing client_condensed_data_cache, ends before aggregate_condensed_data.',
            server_scope='Entire Server.aggregate_condensed_data, including CLR, global training and original I/O. '
                         'Final global evaluation excluded. Round 5 includes original full 200-epoch global training.',
            runtime='CUDA synchronize / perf_counter / CUDA synchronize; seconds, same old Stage1 boundary.',
            peak='Per-phase absolute torch.cuda.max_memory_allocated / 2**30 GiB, includes persistent tensors; not nvidia-smi whole-card usage.',
            energy='NVML cumulative GPU mJ difference / 1e6 kJ; GPU board including idle, excludes CPU/RAM. '
                   'Valid only under observed isolation, not a per-process hardware energy counter.',
            isolation=f'Physical GPU{gpu}, logical cuda:0; no foreign compute/graphics process at admission; continuous NVML polling target 20 ms. '
                      'Not an OS-enforced reservation. Any observed co-tenant invalidates attempt.',
            allocator_limit_mib=None, allocator_config=os.environ['PYTORCH_ALLOC_CONF'],
            allocator_fraction_observed=allocator_fraction_observed,
            allocator_limit_policy='No per-process allocator cap set by this tool',
            provenance='Source snapshot and configured dataset profiles. '
                       'All datasets use 500 synthesis iterations per latest user instruction; '
                       'CIFAR10/100 test snapshots override native 700 defaults, original config unchanged.'))
        meter = CostMeter(torch, nvml, guard, root)
        recipe.COST_METER = meter
        attach_progress(recipe, meter, RoCoFed_params)
        meter.save('initializing')
        runner = recipe.FLRecipe()
        meter.save()
        runner.fl_train()
        assert set(meter.rounds) == {'1','2','3','4','5'}
        assert all(set(v) == {'client','server'} for v in meter.rounds.values())
        assert [v['round'] for v in meter.evaluations] == [1,2,3,4,5]
        assert len(runner.results['test_err']) == len(runner.results['test_l']) == 5
        assert len(meter.server_training) == 1
        assert any(v['fl_round'] == 5 and v['epochs'] == 200 and v['completed'] for v in meter.server_training)
        guard.require_clean()
        cumulative = {}
        for phase in ('client','server'):
            rows = [meter.rounds[str(r)][phase] for r in range(1,6)]
            energies = [r['gpu_board_energy_kj'] for r in rows]
            cumulative[phase] = dict(runtime_s=sum(r['runtime_s'] for r in rows),
                peak_allocated_gib=max(r['peak_allocated_gib'] for r in rows),
                gpu_board_energy_kj=sum(energies) if all(e is not None for e in energies) else None)
        pending_result = dict(status='complete', dataset=dataset, defense='RoCoFed', attack='Static_LabFlp',
            physical_gpu=gpu, finished=u.now(), reporting_round=5, round5=meter.rounds['5'],
            cumulative_rounds1_5=cumulative, evaluations=meter.evaluations)
        success = True
    except BaseException:
        error = traceback.format_exc()
        if meter:
            meter.save('failed', error)
        u.dump(root/'failure.json', dict(time=u.now(), error=error))
        raise
    finally:
        isolation = guard.finish()
        u.dump(root/'isolation.json', isolation)
        check = dict(original_source_unchanged=before == u.fingerprint(),
            original_logs_unchanged=logs_before == u.log_inventory(),
            write_audit_enabled=writes is not None,
            all_python_writes_inside_run_root=writes is not None,
            python_write_paths=sorted(writes) if writes is not None else [])
        u.dump(root/'isolation_check.json', check)
        valid = isolation['valid'] and check['original_source_unchanged'] and check['original_logs_unchanged']
        if success and valid:
            meter.save('complete')
            u.dump(root/'result.json', pending_result)
        elif success:
            meter.save('invalid', 'Observed isolation or original-file verification failed')
            u.dump(root/'invalid_result.json', pending_result)
        if not valid:
            raise RuntimeError('Isolation/original-file verification failed; results invalid, preserve attempt')
    print('[Stage1ProbeComplete] '+str(root), flush=True)


def import_check(root, dataset):
    root.mkdir()
    source, work = prepare(root, dataset)
    configure_environment(root, source, work, cpu_only=True)
    writes = u.install_write_audit(root)
    import fl_recipe as recipe
    from param_managers.RoCoFed_params import RoCoFed_params
    from param_managers.clr_params import hyper_params
    assert hasattr(recipe, 'FLRecipe') and hasattr(recipe.Server, 'aggregate_condensed_data')
    assert RoCoFed_params['syn_delta'] == 5 and hyper_params['img_size'] == PROFILES[dataset]['img_size']
    u.dump(root/'import_check.json', dict(status='complete', dataset=dataset,
        gpu_training_executed=False, all_python_writes_inside_run_root=True, paths=sorted(writes)))
    print('[ImportCheckComplete]', dataset, flush=True)




if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Measure one dataset through native Stage1 rounds1-5')
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--dataset', choices=PROFILES, required=True)
    parser.add_argument('--gpu', type=int, default=u.runtime.gpu_index())
    parser.add_argument('--clr-batch-size', type=int,
                        help='Explicit CLR batch override, recorded in the run manifest')
    parser.add_argument('--import-check', action='store_true')
    args = parser.parse_args()
    if args.clr_batch_size is not None:
        if args.clr_batch_size <= 0:
            parser.error('--clr-batch-size must be positive')
        PROFILES[args.dataset] = dict(PROFILES[args.dataset], clr_batch_size=args.clr_batch_size)
    root = args.root.expanduser().resolve()
    assert BASE.resolve() in root.parents and u.PROJECT.resolve() not in root.parents
    assert not root.exists(), 'Refusing to overwrite an existing run directory'
    root.parent.mkdir(parents=True, exist_ok=True)
    if args.import_check:
        import_check(root, args.dataset)
    else:
        run_one(root, args.dataset, args.gpu)
