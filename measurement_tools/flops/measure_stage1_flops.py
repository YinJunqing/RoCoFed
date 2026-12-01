"""One selected isolated-output Stage1 Client probe from twelve profiles.

Eleven FLOPs-only entries permit co-tenancy. Tiny IPC20 additionally measures
native phase peak/board energy under the original exclusive NVML guard. The
three basic IPC10 entries intentionally remain separate from the IPC sweep.
"""
import argparse
import ast
from collections import Counter
import copy
import importlib
import json
import os
from pathlib import Path
import random
import sys
import time
import traceback

sys.dont_write_bytecode = True
from _flops_paths import TOOLS, REFERENCES, PRIOR_RESULTS, output_base, install_snapshot_compatibility, load_reference
BASE = output_base('stage1_client')
sys.path.insert(0, str(TOOLS))
import stage1_overhead as p
u = p.u
install_snapshot_compatibility(u)
REF_PATHS = {d: REFERENCES/'stage1'/f'{d}.json' for d in ('cifar10', 'cifar100', 'tinyimagenet')}
REF = {k:load_reference(f) for k,f in REF_PATHS.items()}
JOBS = [dict(key=f'basic_{d}_ipc10', dataset=d, ipc=10, exclusive=False)
        for d in REF]
JOBS += [dict(key=f'sweep_{d}_ipc{ipc}', dataset=d, ipc=ipc,
              exclusive=d=='tinyimagenet' and ipc==20)
         for ipc in (5,10,20) for d in REF]
JOB_MAP = {j['key']:j for j in JOBS}
SPECIAL = JOBS[-1]['key']
THREAD_KEYS = ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS',
               'NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS','VECLIB_MAXIMUM_THREADS')
CONTRACT = dict(
    method='RoCoFed', stage=1, attack='Static_LabFlp', executed_rounds=[1],
    reporting_round=1, synthesis_iterations=500,
    boundary='Original Stage1 Client phase: after clearing client_condensed_data_cache, before aggregate_condensed_data; all participating client synthesis, poisoning and original I/O. Server CLR/global evaluation excluded from Client FLOPs.',
    flops='Sum original registered conv/GEMM forward and actual backward FLOPs over the full Client phase; multiply-add=2. Direct TorchDispatchMode calls each operator exactly once. Includes frozen-network input gradients actually executed; does not substitute 2x/3x forward estimates.',
    exclusions='BN, activation, pooling, augmentation elementwise/grid-sampling, reductions, SGD elementwise and all unregistered operators are inventoried but not assigned speculative FLOPs. Not exhaustive hardware instruction count, not FLOP/s.',
    configuration='Scientific settings from the successful IPC10 overhead manifest per dataset; only img_per_class changes for IPC5/20. Historical allocator caps are not applied. Native total_rounds410 schedule retained, execution loop ends after native round1 evaluation. No replayed samples/models or reduced synthesis work.',
    units=dict(flops='FLOPs',peak='GiB (2**30 bytes)',energy='kJ (1e6 NVML mJ)'),
    energy='Tiny IPC20 only: NVML accumulated GPU board mJ difference during original Client phase /1e6. Idle included, CPU/RAM excluded. Native CUDA-synchronized phase boundaries. No co-tenant attribution, idle subtraction or scaling.',
    peak='Tiny IPC20 only: absolute per-phase torch.cuda.max_memory_allocated /2**30. Includes simulator persistent tensors, not a standalone physical edge device.',
    isolation='First11 FLOPs-only may share GPUs and have no reported peak/energy. Tiny IPC20 uses original 20ms exclusive guard, rejecting any observed foreign compute/graphics process or monitor error.',
    observer='Counter, progress logging and isolation observer overhead is included in measured Tiny IPC20 energy/runtime; no uninstrumented runtime claim.',
    round_caveat='Prior table peak/energy values were round5. These probes are round1 by explicit request and must not be represented as same-round joint measurements with historical values.',
    duplicates='Basic IPC10 rows and sweep IPC10 rows are separate real runs, not replicated values.',
    output='Separate per-entry source/work/log/sample/model/metrics directories; source project and old results remain read-only.')


def read(path):
    return json.loads(path.read_text()) if path.exists() else None


def norm(value):
    return json.loads(json.dumps(value))


def expected(job):
    ref = REF[job['dataset']]
    return {
        'common_params.py':dict(ref['common_params']),
        'data_related_params.py':dict(ref['dataset_params']),
        'client_params.py':dict(ref['client_params']),
        'RoCoFed_params.py':dict(ref['RoCoFed_params'],img_per_class=job['ipc'],
            im_dim=tuple(ref['RoCoFed_params']['im_dim'])),
        'clr_params.py':dict(ref['CLR_params'])}


def prepare(root,job):
    dataset = job['dataset']
    p.PROFILES[dataset]['clr_batch_size'] = REF[dataset]['CLR_params']['batch_size']
    source,work = p.prepare(root,dataset)
    settings = expected(job)
    for name,values in settings.items():
        target = source/'param_managers'/name
        u.replace_defaults(target,values)
        assert norm(u.defaults(target)) == norm(values),name
    recipe = source/'fl_recipe/fl_recipe.py'
    text = recipe.read_text()
    assert text.count('for current_round in range(1, 6):') == 1
    text = text.replace('for current_round in range(1, 6):',
                        'for current_round in range(1, 2):')
    ast.parse(text)
    recipe.write_text(text)
    cfg = settings['RoCoFed_params.py']
    assert cfg['train_syn_epochs']==500 and cfg['syn_delta']==5 and cfg['server_epochs']==200
    assert settings['common_params.py']['total_rounds']==410
    assert settings['common_params.py']['attack_frequency']==1
    snapshot = read(root/'snapshot.json')
    snapshot.update(job=job,reference_manifest=str(REF_PATHS[dataset]),
        reference_sha256=u.sha(REF_PATHS[dataset]),effective_defaults=norm(settings),
        executed_rounds=[1],contract=CONTRACT)
    u.dump(root/'snapshot.json',snapshot)
    return source,work


def counter_class():
    from torch.utils._python_dispatch import TorchDispatchMode
    from torch.utils.flop_counter import flop_registry
    class DirectFlops(TorchDispatchMode):
        def __init__(self):
            super().__init__()
            self.counts,self.uncounted = Counter(),Counter()
        def __torch_dispatch__(self,func,types,args=(),kwargs=None):
            kwargs = {} if kwargs is None else kwargs
            out = func(*args,**kwargs)
            packet = func._overloadpacket
            formula = flop_registry.get(packet)
            if formula is None:
                self.uncounted[str(packet)] += 1
            else:
                value = int(formula(*args,**kwargs,out_val=out))
                assert value >= 0
                self.counts[str(packet)] += value
            return out
        @property
        def total(self):
            return sum(self.counts.values())
    return DirectFlops


class SharedGuard:
    """No exclusivity claim and no energy measurement for FLOPs-only entries."""
    def __init__(self,nvml):
        self.nvml,self.phase = nvml,'initializing'
        self.foreign,self.errors = [],[]
        self.initial = nvml.processes()
    def require_clean(self):
        pass
    def finish(self):
        return dict(mode='shared_flops_only',exclusive_required=False,
            energy_measurement_valid=False,initial_processes=self.initial,
            final_processes=self.nvml.processes())


class Meter(p.CostMeter):
    def __init__(self,*args,job,**kwargs):
        super().__init__(*args,**kwargs)
        self.job,self.counter,self.active_counter,self.clients = job,None,False,[]

    def save(self,status='running',error=None):
        u.dump(self.root/'metrics.json',dict(status=status,updated=u.now(),
            wall_elapsed_s=time.perf_counter()-self.wall_start,
            current_round=self.round_id,current_phase=self.phase,rounds=self.rounds,
            round_details=self.details,server_global_training=self.server_training,
            completed_full_rounds=[v['round'] for v in self.evaluations
                if set(self.rounds.get(str(v['round']),{}))=={'client','server'}],
            client_measurement_count=len(self.clients),error=error,
            isolation_required=self.job['exclusive'],
            isolation_valid_so_far=(not self.guard.foreign and not self.guard.errors)
                if self.job['exclusive'] else None,
            measurement_mode='exclusive_three_metrics' if self.job['exclusive'] else 'shared_flops_only'))

    def begin(self,phase,rnd,server):
        if self.job['exclusive']:
            super().begin(phase,rnd,server)
        else:
            assert self.phase is None and rnd==1
            if phase=='client':
                assert rnd in server.attack_rounds and len(server.mal_client_ids)>0
                self.details[str(rnd)] = dict(participants=list(server.participants),
                    malicious_ids=list(server.mal_client_ids),
                    participant_data_size=int(server.participant_data_size),attack_active=True)
            self.round_id,self.phase = int(rnd),phase
            self.guard.phase = phase
            self.torch.cuda.synchronize()
            self.t0 = time.perf_counter()
            self.save()
            print('[PhaseBegin]',rnd,phase,flush=True)
        if phase=='client':
            self.counter = counter_class()()
            self.counter.__enter__()
            self.active_counter = True

    def end(self,phase):
        if phase=='client':
            assert self.active_counter
            self.counter.__exit__(None,None,None)
            self.active_counter = False
        if self.job['exclusive']:
            super().end(phase)
        else:
            assert self.phase==phase
            self.torch.cuda.synchronize()
            self.rounds.setdefault(str(self.round_id),{})[phase] = dict(
                round=self.round_id,phase=phase,
                auxiliary_instrumented_runtime_s=time.perf_counter()-self.t0,
                peak_allocated_gib=None,gpu_board_energy_kj=None,
                metrics_not_measured=['peak_memory','energy'],co_tenancy_allowed=True)
            self.phase = None
        if phase=='client':
            assert self.counter.total > 0
            self.rounds[str(self.round_id)][phase].update(flops=self.counter.total,
                tflops=self.counter.total/1e12,
                counted_flops_by_operator=dict(self.counter.counts),
                uncounted_operator_calls=dict(self.counter.uncounted))
            print('[ClientPhaseFLOPs]',self.counter.total,flush=True)
        self.save()


def attach(recipe,meter,params):
    native = recipe.Client.local_data_synthesis
    def synthesis(client):
        assert meter.phase=='client' and meter.active_counter
        meter.guard.require_clean()
        start_count = meter.counter.total
        started = time.perf_counter()
        if meter.job['exclusive']:
            meter.torch.cuda.synchronize()
        value = native(client)
        if meter.job['exclusive']:
            meter.torch.cuda.synchronize()
        row = dict(round=int(client.server.current_round),client_id=int(client._id),
            flops=meter.counter.total-start_count,
            auxiliary_instrumented_runtime_s=time.perf_counter()-started,
            synthetic_sample_count=len(value[1]),trainable_classes=list(client.trainable_classes),
            local_dist={str(k):int(v) for k,v in (client.local_dist.items()
                if isinstance(client.local_dist,dict) else enumerate(client.local_dist))},
            synthesis_iterations=params['train_syn_epochs'])
        meter.clients.append(row)
        with (meter.root/'client_progress.jsonl').open('a') as f:
            f.write(json.dumps(row)+'\n')
        print('[ClientFLOPs]',row['client_id'],row['flops'],flush=True)
        meter.save()
        meter.guard.require_clean()
        return value
    recipe.Client.local_data_synthesis = synthesis
    algorithm = importlib.import_module('agr_methods.RoCoFed')
    native_train = algorithm.train_syn_model
    def global_train(net,data,current_round):
        row = dict(fl_round=meter.round_id,epochs=params['server_epochs'],completed=False)
        meter.server_training.append(row)
        result = native_train(net,data,current_round)
        row['completed'] = True
        return result
    algorithm.train_syn_model = global_train


def worker(key,gpu):
    job = JOB_MAP[key]
    root = BASE/'runs'/key
    assert not root.exists()
    root.mkdir(parents=True)
    source_before,logs_before = u.fingerprint(),u.log_inventory()
    nvml = u.Nvml(gpu)
    if job['exclusive']:
        assert not nvml.processes(),'Exclusive admission refused'
    guard = u.ExclusiveGuard(nvml) if job['exclusive'] else SharedGuard(nvml)
    meter,writes,pending = None,None,None
    succeeded = False
    try:
        source,work = prepare(root,job)
        p.configure_environment(root,source,work,gpu=gpu)
        writes = u.install_write_audit(root)
        import numpy as np
        import torch
        import torch.utils.flop_counter as fc
        torch.cuda.set_device(0)
        assert torch.cuda.device_count()==1
        assert any(r['pid']==os.getpid() for r in nvml.processes())
        if not job['exclusive']:
            torch.set_num_threads(1)
        seed = REF[job['dataset']]['dataset_params']['seed']
        random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
        import fl_recipe as recipe
        from param_managers.common_params import common_params
        from param_managers.data_related_params import dataset_related_params
        from param_managers.RoCoFed_params import RoCoFed_params
        from param_managers.client_params import client_params
        from param_managers.clr_params import hyper_params
        actual = [vars(common_params),vars(dataset_related_params),client_params,RoCoFed_params,hyper_params]
        for value,wanted in zip(actual,expected(job).values()):
            assert norm(value)==norm(wanted)
        guard.require_clean()
        u.dump(root/'manifest.json',dict(job=job,physical_gpu=gpu,pid=os.getpid(),
            started=u.now(),python=sys.executable,torch=torch.__version__,cuda=torch.version.cuda,
            gpu_name=torch.cuda.get_device_name(0),cuda_visible_devices=os.environ['CUDA_VISIBLE_DEVICES'],
            effective_defaults=norm(expected(job)),contract=CONTRACT,
            source_fingerprint=source_before,reference_sha256=u.sha(REF_PATHS[job['dataset']]),
            flop_formula_file=fc.__file__,flop_formula_sha256=u.sha(Path(fc.__file__)),
            dependencies_sha256={str(f):u.sha(f) for f in (TOOLS/'stage1_overhead.py',TOOLS/'stage2_overhead.py')},
            allocator_limit_mib=None,allocator_fraction_observed=torch.cuda.get_per_process_memory_fraction(0),
            cpu_threads=torch.get_num_threads(),thread_environment={k:os.environ.get(k) for k in THREAD_KEYS},
            thread_policy='Preserve old native settings for exclusive energy; FLOPs-only probes use one CPU thread to avoid process/thread exhaustion without changing theoretical FLOPs.'))
        meter = Meter(torch,nvml,guard,root,job=job)
        recipe.COST_METER = meter
        attach(recipe,meter,RoCoFed_params)
        meter.save('initializing')
        runner = recipe.FLRecipe()
        runner.fl_train()
        assert set(meter.rounds)=={'1'} and set(meter.rounds['1'])=={'client','server'}
        assert [r['round'] for r in meter.evaluations]==[1]
        assert len(runner.results['test_err'])==len(runner.results['test_l'])==1
        assert len(meter.clients)==len(runner.server.participants)
        assert {v['client_id'] for v in meter.clients}==set(runner.server.participants)
        assert not meter.server_training,'Round1 should retain native CLR-only schedule'
        pending = dict(status='complete',job=job,physical_gpu=gpu,reporting_round=1,
            finished=u.now(),client=meter.rounds['1']['client'],
            participating_clients=list(runner.server.participants),actual_client_calls=len(meter.clients),
            per_client_synthesis_flops_sum=sum(v['flops'] for v in meter.clients),
            surrounding_phase_flops=meter.counter.total-sum(v['flops'] for v in meter.clients),
            evaluations=meter.evaluations,contract=CONTRACT)
        guard.require_clean()
        succeeded = True
    except BaseException:
        error = traceback.format_exc()
        if meter:
            if meter.active_counter:
                meter.counter.__exit__(*sys.exc_info());meter.active_counter=False
            meter.save('failed',error)
        u.dump(root/'failure.json',dict(time=u.now(),traceback=error))
        raise
    finally:
        isolation = guard.finish()
        u.dump(root/'isolation.json',isolation)
        check = dict(original_source_unchanged=source_before==u.fingerprint(),
            original_logs_unchanged=logs_before==u.log_inventory(),
            all_python_writes_inside_run_root=writes is not None,
            python_write_paths=sorted(writes) if writes is not None else [])
        u.dump(root/'isolation_check.json',check)
        valid = all(check[k] for k in ('original_source_unchanged','original_logs_unchanged',
                                      'all_python_writes_inside_run_root'))
        if job['exclusive']:
            valid = valid and isolation['valid']
        if succeeded and valid:
            meter.save('complete')
            u.dump(root/'client_result.json',pending)
            u.dump(root/'exit.json',dict(code=0,finished=u.now()))
        elif root.exists():
            u.dump(root/'exit.json',dict(code=1,finished=u.now(),verification_valid=valid))
        if not valid:
            raise RuntimeError('Source/log/write-audit or required exclusive verification failed')
    print('[Stage1ClientComplete]',key,flush=True)


def self_test():
    os.environ['CUDA_VISIBLE_DEVICES']=''
    import numpy as np
    import torch
    from types import SimpleNamespace
    torch.set_num_threads(1)
    mode = counter_class()
    for grad,total in ((False,96),(True,144)):
        x=torch.ones((2,4),requires_grad=grad);w=torch.ones((4,3),requires_grad=True)
        with mode() as count:(x@w).sum().backward()
        assert count.total==total
    # Exercise the exact native synthesis function, including input-only backward
    # through frozen weights, augmentation, image SGD and file I/O. Unit-test
    # dimensions/iterations are not scientific-run settings. Fix only its clock
    # in this CPU unit test so native time-seeded augmentation is comparable.
    root = BASE/'unit_test'
    root.mkdir()
    before = u.fingerprint()
    source,work = prepare(root,JOB_MAP[JOBS[0]['key']])
    p.configure_environment(root,source,work,cpu_only=True)
    import roles.client as cm
    native = cm.Client.local_data_synthesis_formal
    g = native.__globals__
    saved = dict(g)
    class TinyEmbed(torch.nn.Module):
        def __init__(self):
            super().__init__();self.layer=torch.nn.Conv2d(3,4,3,padding=1)
        def reset_weights(self):self.layer.reset_parameters()
        def embed(self,x):return torch.relu(self.layer(x)).mean((2,3))
    cfg = dict(img_per_class=2,color_ch=3,im_dim=(8,8),train_init=True,
        train_batch_size=3,train_syn_lr=1.,train_syn_momentum=.5,train_syn_epochs=2,
        dsa=True,syn_visualization=False)
    g.update(RoCoFed_params=cfg,common_params=SimpleNamespace(device='cpu',MIN_SAMPLES_THRESHOLD=32),
        dataset_related_params=SimpleNamespace(num_classes=2,dataset='unit',seed=42,dirichlet_alpha=.5),
        syn_model_initialization=TinyEmbed,clean_cuda_memory=lambda:None,
        time=SimpleNamespace(time=lambda:123456.))
    images=torch.linspace(-1,1,6*3*8*8).reshape(6,3,8,8)
    def run(counted):
        torch.manual_seed(42);np.random.seed(42);random.seed(42)
        obj=SimpleNamespace(image_syn=None,label_syn=None,images_all=images.clone(),
            indices_class={0:[0,1,2],1:[3,4,5]},trainable_classes=[0,1],
            local_dist=[3,3],_id=0,server=SimpleNamespace(current_round=1))
        count=mode()
        if counted:
            with count:result=native(obj)
        else:result=native(obj)
        return result,torch.get_rng_state().clone(),np.random.get_state(),count
    try:
        a,ar,an,_=run(False)
        b,br,bn,c=run(True)
        assert all(torch.equal(x,y) for x,y in zip(a,b))
        assert torch.equal(ar,br) and np.array_equal(an[1],bn[1])
        assert c.counts['aten.convolution']>0 and c.counts['aten.convolution_backward']>0
    finally:
        for key,value in saved.items():g[key]=value
    checkroot=BASE/'config_checks';checkroot.mkdir()
    for job in JOBS:
        path=checkroot/job['key'];path.mkdir();prepare(path,job)
    assert before==u.fingerprint()
    u.dump(BASE/'preflight.json',dict(status='passed',time=u.now(),cpu_only=True,
        linear_tests=[96,144],native_synthesis_outputs_equal=True,
        rng_equal=True,frozen_input_backward_counted=True,
        native_unit_flops=c.total,counted_ops=dict(c.counts),
        configuration_checks=[j['key'] for j in JOBS],
        scientific_runs_have_500_iterations=True,script_sha256=u.sha(Path(__file__)),
        reference_hashes={d:u.sha(f) for d,f in REF_PATHS.items()},
        original_source_unchanged=True,contract=CONTRACT))
    print('[PreflightPassed]',c.total,flush=True)




if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Measure one Stage1 Client probe')
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--self-test', action='store_true')
    mode.add_argument('--worker', choices=JOB_MAP)
    parser.add_argument('--gpu', type=int)
    args = parser.parse_args()
    if args.self_test:
        self_test()
    else:
        if args.gpu is None:
            parser.error('--gpu is required with --worker')
        worker(args.worker, args.gpu)
