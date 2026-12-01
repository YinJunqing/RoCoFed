"""One selected CIFAR10 Stage2 Client measurement from nine defense profiles.

Opt-in wrapper only: preserves algorithms, datasets, seeds, local SGD, attack,
pretrained RoCoFed inputs and native evaluation. All outputs are independent.
Client FLOPs use the installed PyTorch formulas, without operator decomposition
or re-execution. Conv/GEMM forward AND backward, multiply-add=2 FLOPs. Other
operators are inventoried and explicitly not claimed as exhaustive FLOPs.
"""
import argparse
from collections import Counter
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
from _flops_paths import TOOLS, REFERENCES, PRIOR_RESULTS, output_base, install_snapshot_compatibility, load_reference, gpu_index
BASE = output_base('stage2_cifar10')
METER = TOOLS/'stage2_overhead.py'
REFERENCE = REFERENCES/'stage2/cifar10_multi_krum.json'
GPU = gpu_index(1)
METHODS = ('multi_krum','bulyan','fltrust','FedRoLA_LASI','FedRoLA_PCSI',
           'lasa','FedLAW','BANT','RoCoFed')
spec = importlib.util.spec_from_file_location('old_stage2_meter',METER)
p = importlib.util.module_from_spec(spec)
spec.loader.exec_module(p)
install_snapshot_compatibility(p)
p.BASE = BASE
p.DEFENSES = METHODS
REF = load_reference(REFERENCE)
ORIGINAL_PREPARE = p.prepare
ORIGINAL_DUMP = p.dump
ORIGINAL_GUARD = p.ExclusiveGuard
HOLDER = {}

CONTRACT = dict(
    dataset='cifar10',stage=2,executed_rounds=[1],model_attack='min_max',
    defenses=METHODS,physical_gpu=GPU,
    flops='Sum theoretical registered conv/GEMM FLOPs over actual Client.local_train forward/backward executions; FedLAW additionally includes second client pass and per-client returned-loss evaluation; multiply-add=2 FLOPs. Not FLOP/s, not estimated from runtime, not a full GPU instruction count.',
    excluded_flop_operations='BatchNorm, activation, pooling, optimizer elementwise operations, loss reductions and other unregistered ops are not assigned speculative FLOPs. Actual uncounted operators saved per call.',
    execution_policy='Direct TorchDispatchMode observes original operations, calls each once, no decompose/replay/extra forward/backward. Counter overhead is included in energy and auxiliary runtime.',
    client_scope='Client.local_train including loader/transfers, original SGD and train/eval-mode changes; plus FedLAW per-client loss evaluation. Excludes server model copies, update flattening/collection, server provisional model, defense aggregation, attack construction and global evaluation.',
    aggregation='Total FLOPs and energy of all actual client calls in one FL round; peak=max absolute per-call PyTorch allocated peak. Also save per-client totals, distinct-client count and executed-pass count. Never substitute fictitious malicious client training for the native min_max agr_updates attack.',
    memory='Absolute per-call torch.cuda.max_memory_allocated /2**30 GiB, compatible with prior phase metric; includes simulator resident server/other tensors. Baseline and peak increment also saved; not standalone edge-device process memory.',
    energy='NVML cumulative GPU mJ delta /1e6 kJ over each measured client call; sum disjoint calls, including board idle, excluding server/inter-call intervals and CPU/RAM. Any unresolved call makes full energy unresolved, never zero-filled.',
    isolation='Selected physical GPU only; no compute/graphics co-tenants at admission and throughout run, 20ms guard. Observed isolation, not OS reservation. Any foreign PID/monitor error invalidates attempt.',
    scientific_configuration='Match successful prior CIFAR10 single-round Stage2 measurement manifest, changing defense only; local epochs2, batch64, total_rounds410 original schedule. RoCoFed exact native Static_LabFlp epoch700 round24 paired inputs. No algorithm improvements or source-project writes.')


def read(path):
    return json.loads(path.read_text()) if path.exists() else None


def prepare(root,dataset,defense):
    assert dataset == 'cifar10'
    source,work,artifacts = ORIGINAL_PREPARE(root,dataset,defense)
    settings = {
        'common_params.py':dict(REF['common'],defense_method=defense,device='cuda:0',device_ids='0'),
        'data_related_params.py':REF['dataset_params'],
        'client_params.py':REF['client'],
        'RoCoFed_params.py':dict(REF['rocofed'],im_dim=tuple(REF['rocofed']['im_dim'])),
        'fltrust_params.py':REF['fltrust'],
    }
    for name,values in settings.items():
        path=source/'param_managers'/name
        p.replace_defaults(path,values)
        assert json.loads(json.dumps(p.defaults(path))) == json.loads(json.dumps(values))
    snapshot=read(root/'snapshot.json')
    snapshot.update(client_contract=CONTRACT,reference_manifest=str(REFERENCE),
                    reference_sha256=p.sha(REFERENCE),meter_sha256=p.sha(METER))
    ORIGINAL_DUMP(root/'snapshot.json',snapshot)
    return source,work,artifacts


p.prepare=prepare


def counter_class():
    from torch.utils._python_dispatch import TorchDispatchMode
    from torch.utils.flop_counter import flop_registry
    class DirectFlops(TorchDispatchMode):
        def __init__(self):
            super().__init__()
            self.counts=Counter()
            self.uncounted=Counter()
        def __torch_dispatch__(self,func,types,args=(),kwargs=None):
            kwargs={} if kwargs is None else kwargs
            out=func(*args,**kwargs)
            packet=func._overloadpacket
            formula=flop_registry.get(packet)
            if formula is None:
                self.uncounted[str(packet)]+=1
            else:
                value=int(formula(*args,**kwargs,out_val=out))
                assert value >= 0
                self.counts[str(packet)]+=value
            return out
        @property
        def total(self):
            return sum(self.counts.values())
    return DirectFlops


class ClientMeter:
    def __init__(self,root,torch,guard):
        self.root,self.torch,self.guard=root,torch,guard
        self.Counter=counter_class()
        self.calls=[]
        self.probe_depth=0
        self.loader_to_client={}
        self.method=None

    def measure(self,kind,cid,samples,operation):
        self.guard.require_clean()
        self.guard.phase=f'client_{kind}_{cid}'
        counter=self.Counter()
        self.torch.cuda.synchronize()
        self.torch.cuda.reset_peak_memory_stats()
        baseline=self.torch.cuda.memory_allocated()
        e0=self.guard.nvml.energy()
        t0=time.perf_counter()
        with counter:
            value=operation()
        self.torch.cuda.synchronize()
        duration=time.perf_counter()-t0
        e1=self.guard.nvml.energy()
        peak=self.torch.cuda.max_memory_allocated()
        assert e1 >= e0 and counter.total > 0
        record=dict(round=1,client_id=int(cid),kind=kind,data_samples=int(samples),
            flops=counter.total,gflops=counter.total/1e9,
            counted_flops_by_operator=dict(counter.counts),
            uncounted_operator_calls=dict(counter.uncounted),
            runtime_s=duration,peak_allocated_gib=peak/2**30,
            baseline_allocated_gib=baseline/2**30,
            peak_increment_gib=(peak-baseline)/2**30,
            peak_reserved_gib=self.torch.cuda.max_memory_reserved()/2**30,
            energy_counter_start_mj=e0,energy_counter_end_mj=e1,
            raw_gpu_board_energy_kj=(e1-e0)/1e6,
            gpu_board_energy_kj=(e1-e0)/1e6 if e1>e0 else None,
            energy_unresolved=e1==e0)
        self.guard.phase='outside_client_measurement'
        self.guard.require_clean()
        self.calls.append(record)
        with (self.root/'client_calls.jsonl').open('a') as f:
            f.write(json.dumps(record)+'\n')
        ORIGINAL_DUMP(self.root/'client_progress.json',dict(status='running',
            method=self.method,completed_calls=len(self.calls),latest=record))
        logging.info('[ClientCost] '+json.dumps(record))
        print('[ClientCost]',kind,cid,'FLOPs',record['flops'],flush=True)
        return value

    def finish(self,server):
        expected=set(server.ben_client_ids)
        normal=[r for r in self.calls if r['kind']=='train']
        assert {r['client_id'] for r in normal} == expected and len(normal)==len(expected)
        if self.method=='FedLAW':
            for kind in ('probe_train','probe_loss'):
                rows=[r for r in self.calls if r['kind']==kind]
                assert len(rows)==len(expected) and {r['client_id'] for r in rows}==expected
        else:
            assert len(self.calls)==len(normal)
        by_client={}
        for r in self.calls:
            by_client.setdefault(str(r['client_id']),[]).append(r)
        def aggregate(rows):
            energy=[v['gpu_board_energy_kj'] for v in rows]
            return dict(flops=sum(v['flops'] for v in rows),
                gflops=sum(v['flops'] for v in rows)/1e9,
                tflops=sum(v['flops'] for v in rows)/1e12,
                runtime_s=sum(v['runtime_s'] for v in rows),
                peak_allocated_gib=max(v['peak_allocated_gib'] for v in rows),
                peak_increment_gib=max(v['peak_increment_gib'] for v in rows),
                raw_gpu_board_energy_kj=sum(v['raw_gpu_board_energy_kj'] for v in rows),
                gpu_board_energy_kj=sum(energy) if all(e is not None for e in energy) else None,
                unresolved_call_count=sum(e is None for e in energy),call_count=len(rows))
        return dict(status='complete',dataset='cifar10',defense=self.method,round=1,
            physical_gpu=GPU,finished=p.now(),contract=CONTRACT,
            participated_clients=list(server.participants),
            actual_client_ids=sorted(expected),distinct_executed_clients=len(expected),
            malicious_participants=list(server.mal_client_ids),
            local_training_passes=sum(v['kind'] in ('train','probe_train') for v in self.calls),
            total=aggregate(self.calls),
            per_client={cid:aggregate(rows) for cid,rows in by_client.items()})


def install_hooks(recipe,meter):
    native_train=recipe.Client.local_train
    def local_train(client,net):
        assert client.server.current_round==1
        meter.loader_to_client[id(client.data_loader)]=client._id
        kind='probe_train' if meter.probe_depth else 'train'
        return meter.measure(kind,client._id,client.data_size,lambda:native_train(client,net))
    recipe.Client.local_train=local_train
    native_probe=recipe.Server.get_fedlaw_probe_updates
    def get_probe(server,net):
        meter.probe_depth+=1
        try:
            return native_probe(server,net)
        finally:
            meter.probe_depth-=1
    recipe.Server.get_fedlaw_probe_updates=get_probe
    native_loss=recipe.Server._evaluate_loss
    def loss(net,loader):
        if not meter.probe_depth:
            return native_loss(net,loader)
        assert id(loader) in meter.loader_to_client
        cid=meter.loader_to_client[id(loader)]
        samples=len(loader.sampler)
        return meter.measure('probe_loss',cid,samples,lambda:native_loss(net,loader))
    recipe.Server._evaluate_loss=staticmethod(loss)
    native_init=recipe.FLRecipe.__init__
    def init(runner,*args,**kwargs):
        value=native_init(runner,*args,**kwargs)
        HOLDER['runner']=runner
        return value
    recipe.FLRecipe.__init__=init


def run_worker(method):
    root=BASE/'runs'/method
    assert not root.exists()
    before=p.fingerprint()
    def guard_factory(nvml):
        guard=ORIGINAL_GUARD(nvml)
        HOLDER['guard']=guard
        return guard
    p.ExclusiveGuard=guard_factory
    def dump_hook(path,obj):
        if path.name=='manifest.json':
            import torch
            import fl_recipe as recipe
            meter=ClientMeter(root,torch,HOLDER['guard'])
            meter.method=method
            HOLDER['meter']=meter
            install_hooks(recipe,meter)
            import torch.utils.flop_counter as fc
            from param_managers.bant_params import bant_params
            from param_managers.fedlaw_params import fedlaw_params
            obj=dict(obj,client_cost_contract=CONTRACT,bant=bant_params,fedlaw=fedlaw_params,
                flop_formula_file=fc.__file__,flop_formula_sha256=p.sha(Path(fc.__file__)),
                reference_manifest=str(REFERENCE),reference_sha256=p.sha(REFERENCE))
        ORIGINAL_DUMP(path,obj)
    p.dump=dump_hook
    try:
        p.run_one(root,'cifar10',method,GPU)
        assert read(root/'isolation.json')['valid'] is True
        assert before==p.fingerprint()
        result=HOLDER['meter'].finish(HOLDER['runner'].server)
        result['original_source_unchanged']=True
        ORIGINAL_DUMP(root/'client_result.json',result)
        ORIGINAL_DUMP(root/'exit.json',dict(code=0,status='complete',finished=p.now()))
    except BaseException:
        if root.exists():
            ORIGINAL_DUMP(root/'client_failure.json',dict(time=p.now(),error=traceback.format_exc()))
            ORIGINAL_DUMP(root/'exit.json',dict(code=1,status='failed',finished=p.now()))
        raise


def self_test():
    os.environ.update(CUDA_VISIBLE_DEVICES='',XDG_CACHE_HOME=str(BASE/'preflight_cache'))
    import torch
    torch.set_num_threads(1)
    CounterMode=counter_class()
    tests=[]
    for input_grad,expected in ((False,96),(True,144)):
        x=torch.ones((2,4),requires_grad=input_grad)
        w=torch.ones((4,3),requires_grad=True)
        with CounterMode() as counter:
            (x@w).sum().backward()
        assert counter.total==expected,(counter.total,expected)
        tests.append(dict(test='linear_forward_backward',input_gradient=input_grad,flops=counter.total))
    model=torch.nn.Sequential(torch.nn.Conv2d(3,4,3,padding=1),torch.nn.ReLU(),
        torch.nn.Flatten(),torch.nn.Linear(4*8*8,3))
    other=copy.deepcopy(model)
    x=torch.randn(2,3,8,8);y=torch.tensor([0,2])
    a=torch.optim.SGD(model.parameters(),lr=.01,momentum=.9,weight_decay=.0005)
    b=torch.optim.SGD(other.parameters(),lr=.01,momentum=.9,weight_decay=.0005)
    a.zero_grad();loss=torch.nn.functional.cross_entropy(model(x),y);loss.backward();a.step()
    with CounterMode() as counter:
        b.zero_grad();loss2=torch.nn.functional.cross_entropy(other(x),y);loss2.backward();b.step()
    assert torch.equal(loss,loss2)
    assert all(torch.equal(v,other.state_dict()[k]) for k,v in model.state_dict().items())
    assert counter.counts['aten.convolution']>0 and counter.counts['aten.convolution_backward']>0
    tests.append(dict(test='native_execution_equal_with_counter',passed=True,
                      flops=counter.total,counted_ops=dict(counter.counts)))
    checkroot=BASE/'config_checks'
    checkroot.mkdir()
    for method in METHODS:
        root=checkroot/method
        root.mkdir()
        source,work,artifacts=prepare(root,'cifar10',method)
        assert p.defaults(source/'param_managers/client_params.py')==REF['client']
    report=dict(status='passed',time=p.now(),tests=tests,configs=list(METHODS),
        gpu_inventory=None,gpu_inventory_checked=False,cpu_only=True,contract=CONTRACT,meter_sha256=p.sha(METER),
        reference_sha256=p.sha(REFERENCE))
    ORIGINAL_DUMP(BASE/'preflight.json',report)
    print(json.dumps(report),flush=True)




if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Measure one CIFAR10 Client-cost round')
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--self-test', action='store_true')
    mode.add_argument('--worker', choices=METHODS)
    parser.add_argument('--gpu', type=int, default=gpu_index(1))
    args = parser.parse_args()
    GPU = args.gpu
    CONTRACT['physical_gpu'] = GPU
    if args.self_test:
        self_test()
    else:
        run_worker(args.worker)
