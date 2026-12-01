"""CIFAR10 FedLAW: one original round, then isolated repeated-loss energy probes.

Participants remain50 of250. All native train/probe/evaluation operations run
once in the scientific round. Only afterward are captured client losses replayed.
The corrected energy is explicitly a hybrid measurement, not a direct reading
of the original complete round. No historical result or project source is edited.
"""
import argparse
import ast
import copy
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import pickle
import random
import sys
import time

sys.dont_write_bytecode=True
from _flops_paths import TOOLS, REFERENCES, PRIOR_RESULTS, output_base, install_snapshot_compatibility
BASE=output_base('stage2_fedlaw_replay')
PREVIOUS=Path(__file__).resolve().with_name('measure_clients.py')
OLD_RESULT=PRIOR_RESULTS/'cifar10_FedLAW.json'
spec=importlib.util.spec_from_file_location('original_client_meter',PREVIOUS)
m=importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)
p=m.p
BaseMeter=m.ClientMeter
m.BASE=p.BASE=BASE
m.METHODS=('FedLAW',)
TARGET_SECONDS=2.0
MAX_REPETITIONS=4096
CONTRACT=dict(m.CONTRACT,
    defenses=['FedLAW'],
    scientific_configuration='Exact original CIFAR10 FedLAW profile:250 total clients,50 participants, native min_max agr_updates, batch64, local2epochs, seed19491001, exactly one scientific FL round; unchanged training, attacks and aggregation.',
    energy_method='Hybrid: sum direct energy of48 native training calls plus sum per-client mean energy of repeated native loss evaluations. Do NOT add raw native loss energy a second time. Never label the hybrid estimate as a direct full-round reading.',
    replay='After native round/evaluation, reconstruct each captured trained model and restore captured RNG states for each native loss call using its original DataLoader. Include loading/augmentation/transfers, forward and CE loss. No cached-batch substitution, extra SGD, model optimization or idle padding.',
    capture='Before each native probe loss, capture CPU model state and RNG without modifying the live model/RNG. CPU copies and capture occur outside native measurement. Snapshots remain in RAM; no copied checkpoints or samples are written.',
    interval='Use a calibration call and real repeated evaluations to obtain >=2 seconds of work per measured interval. CUDA synchronize at boundaries; NVML accumulated mJ delta/1000/repetition_count gives mean J per evaluation. Calibration/discarded attempts are recorded but excluded from the hybrid sum.',
    benchmark_overhead='Host replay loop, per-repeat RNG restoration and the unchanged FLOPs observer are INCLUDED; model construction/loading, resource waiting and server work are EXCLUDED. No speculative overhead/idle subtraction.',
    validation='Every replay loss matches its native loss within1e-7; every replay FLOPs count matches the native per-call count. Benchmark model weights/buffers unchanged. Native global model and post-round CPU/CUDA/NumPy/Python RNG states restored exactly.',
    peak_policy='Native peaks/FLOPs are recorded separately. Replay peak memory and extra repeated FLOPs must not replace or inflate the native one-round figures.',
    isolation='Selected GPU observed exclusive during native round AND replay; native guard and replay guard both required valid. Foreign process/monitor errors reject attempt, no automatic algorithm changes.')
m.CONTRACT=CONTRACT


def rng_save(torch):
    import numpy as np
    return dict(cpu=torch.get_rng_state().clone(),
        cuda=[v.clone() for v in torch.cuda.get_rng_state_all()] if torch.cuda.is_available() else [],
        numpy=copy.deepcopy(np.random.get_state()),python=random.getstate())


def rng_restore(torch,state):
    import numpy as np
    torch.set_rng_state(state['cpu'])
    if state['cuda']:torch.cuda.set_rng_state_all(state['cuda'])
    np.random.set_state(state['numpy']);random.setstate(state['python'])


def rng_digest(state):
    h=hashlib.sha256(state['cpu'].numpy().tobytes())
    for value in state['cuda']:h.update(value.numpy().tobytes())
    h.update(pickle.dumps(state['numpy'],protocol=4))
    h.update(pickle.dumps(state['python'],protocol=4))
    return h.hexdigest()


def state_digest(state):
    h=hashlib.sha256()
    for name,value in state.items():
        v=value.detach().cpu().contiguous()
        h.update(name.encode());h.update(str(v.dtype).encode());h.update(str(tuple(v.shape)).encode())
        h.update(v.numpy().tobytes())
    return h.hexdigest()


class ReplayMeter(BaseMeter):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.captures=[]
        self.native_loss=None
        self.factory=None

    def capture(self,model,loader,cid):
        assert loader.num_workers==0 and loader.generator is None
        assert getattr(loader.sampler,'generator',None) is None
        before=rng_save(self.torch)
        state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
        assert rng_digest(before)==rng_digest(rng_save(self.torch))
        return dict(client_id=int(cid),loader=loader,state=state,rng=before,
                    training=bool(model.training),model_sha256=state_digest(state))

    def one_replay(self,cap,model):
        rng_restore(self.torch,cap['rng'])
        counter=self.Counter()
        with counter:
            loss=self.native_loss(model,cap['loader'])
        assert counter.total==cap['native_flops'],(counter.total,cap['native_flops'])
        assert math.isfinite(loss) and math.isclose(loss,cap['native_loss'],rel_tol=1e-7,abs_tol=1e-7), (loss,cap['native_loss'])
        return loss

    def replay_client(self,cap,guard):
        torch=self.torch
        guard.require_clean()
        guard.phase='replay_model_preparation'
        model=self.factory()
        model.load_state_dict(cap['state'],strict=True)
        model.train(cap['training'])
        assert state_digest(model.state_dict())==cap['model_sha256']
        torch.cuda.synchronize()
        start=time.perf_counter()
        loss=self.one_replay(cap,model)
        torch.cuda.synchronize()
        calibration=time.perf_counter()-start
        repetitions=min(MAX_REPETITIONS,max(8,math.ceil(TARGET_SECONDS/max(calibration,1e-6))))
        trials=[]
        for attempt in range(4):
            guard.require_clean();guard.phase=f'repeated_loss_client_{cap["client_id"]}'
            torch.cuda.synchronize()
            e0=guard.nvml.energy();t0=time.perf_counter()
            max_difference=0.0
            for _ in range(repetitions):
                value=self.one_replay(cap,model)
                max_difference=max(max_difference,abs(value-cap['native_loss']))
            torch.cuda.synchronize()
            duration=time.perf_counter()-t0;e1=guard.nvml.energy()
            assert e1>=e0
            guard.require_clean()
            valid=duration>=TARGET_SECONDS and e1>e0
            trial=dict(attempt=attempt+1,repetitions=repetitions,runtime_s=duration,
                energy_counter_start_mj=e0,energy_counter_end_mj=e1,
                interval_energy_j=(e1-e0)/1000,
                mean_evaluation_energy_j=(e1-e0)/1000/repetitions if e1>e0 else None,
                valid=valid,max_loss_abs_difference=max_difference,
                replay_flops_per_call=cap['native_flops'])
            trials.append(trial)
            if valid:break
            new_repetitions=min(MAX_REPETITIONS,max(repetitions+1,
                math.ceil(repetitions*max(2.0,TARGET_SECONDS/max(duration,1e-6)*1.1))))
            if new_repetitions==repetitions:raise RuntimeError('Cannot obtain a sufficiently long energy interval')
            repetitions=new_repetitions
        assert trials[-1]['valid'],'Unresolved energy after repeat-window calibration'
        assert state_digest(model.state_dict())==cap['model_sha256']
        row=dict(client_id=cap['client_id'],data_samples=len(cap['loader'].sampler),
            native_loss=cap['native_loss'],native_loss_flops=cap['native_flops'],
            native_rng_sha256=rng_digest(cap['rng']),model_sha256=cap['model_sha256'],
            calibration_s=calibration,calibration_loss=loss,trials=trials,
            mean_evaluation_energy_j=trials[-1]['mean_evaluation_energy_j'],
            model_unchanged=True,loss_and_flops_verified=True,
            repeated_evaluations_including_discarded_and_calibration=1+sum(v['repetitions'] for v in trials))
        with (self.root/'repeated_loss_measurements.jsonl').open('a') as stream:
            stream.write(json.dumps(row)+'\n')
        p.dump(self.root/'replay_progress.json',dict(status='running',latest=row))
        print('[RepeatedLoss]',cap['client_id'],row['mean_evaluation_energy_j'],'J/evaluation',flush=True)
        del model
        return row

    def finish(self,server):
        result=super().finish(server)
        old=m.read(OLD_RESULT)
        assert result['participated_clients']==old['participated_clients']
        assert result['actual_client_ids']==old['actual_client_ids']
        assert result['distinct_executed_clients']==24 and len(result['participated_clients'])==50
        assert result['total']['flops']==old['total']['flops']
        train=[v for v in self.calls if v['kind'] in ('train','probe_train')]
        assert len(train)==48 and len(self.captures)==24
        assert all(v['gpu_board_energy_kj'] is not None for v in train), 'Native training energy unresolved; do not fill zero.'
        native_model_before=state_digest(server.net.state_dict())
        post_round_rng=rng_save(self.torch)
        source_before=p.fingerprint()
        native=m.HOLDER['guard']
        guard=m.ORIGINAL_GUARD(native.nvml)
        rows=[]
        try:
            guard.require_clean()
            for cap in self.captures:rows.append(self.replay_client(cap,guard))
            guard.require_clean()
        finally:
            rng_restore(self.torch,post_round_rng)
            isolation=guard.finish()
            p.dump(self.root/'replay_isolation.json',isolation)
        assert isolation['valid']
        assert native_model_before==state_digest(server.net.state_dict())
        assert rng_digest(post_round_rng)==rng_digest(rng_save(self.torch))
        assert source_before==p.fingerprint()
        training_j=sum(v['gpu_board_energy_kj'] for v in train)*1000
        repeated_loss_j=sum(v['mean_evaluation_energy_j'] for v in rows)
        summary=dict(method='direct_native_training_plus_repeated_loss_means',
            classification='Hybrid estimated one-round Client energy, not a direct full-round counter reading',
            direct_training_calls=48,replayed_distinct_client_loss_calls=24,
            direct_training_energy_j=training_j,
            repeated_loss_mean_energy_sum_j=repeated_loss_j,
            hybrid_client_energy_j=training_j+repeated_loss_j,
            hybrid_client_energy_kj=(training_j+repeated_loss_j)/1000,
            native_full_counter_energy_j=(result['total']['gpu_board_energy_kj']*1000
                if result['total']['gpu_board_energy_kj'] is not None else None),
            native_unresolved_calls=result['total']['unresolved_call_count'],
            post_round_global_model_unchanged=True,post_round_rng_restored_exactly=True,
            all_replay_losses_and_flops_verified=True,all_replay_models_unchanged=True,
            native_flops_match_original=True,participants_unchanged=True,
            total_extra_loss_executions=sum(v['repeated_evaluations_including_discarded_and_calibration'] for v in rows),
            extra_sgd_steps=0,native_scientific_fl_rounds=1,
            replay_loop_and_rng_restoration_overhead_included=True,
            original_source_unchanged=True,contract=CONTRACT)
        p.dump(self.root/'energy_replay_summary.json',summary)
        p.dump(self.root/'replay_progress.json',dict(status='complete',clients_completed=len(rows)))
        result['energy_replay_summary']=summary
        result['contract']=CONTRACT
        return result


def install_hooks(recipe,meter):
    meter.native_loss=recipe.Server._evaluate_loss
    meter.factory=recipe.net_initialization
    native_train=recipe.Client.local_train
    def train(client,net):
        assert client.server.current_round==1
        meter.loader_to_client[id(client.data_loader)]=client._id
        kind='probe_train' if meter.probe_depth else 'train'
        return meter.measure(kind,client._id,client.data_size,lambda:native_train(client,net))
    recipe.Client.local_train=train
    native_probe=recipe.Server.get_fedlaw_probe_updates
    def probe(server,net):
        meter.probe_depth+=1
        try:return native_probe(server,net)
        finally:meter.probe_depth-=1
    recipe.Server.get_fedlaw_probe_updates=probe
    def loss(net,loader):
        if not meter.probe_depth:return meter.native_loss(net,loader)
        cid=meter.loader_to_client[id(loader)]
        cap=meter.capture(net,loader,cid)
        value=meter.measure('probe_loss',cid,len(loader.sampler),lambda:meter.native_loss(net,loader))
        cap.update(native_loss=value,native_flops=meter.calls[-1]['flops'])
        meter.captures.append(cap)
        return value
    recipe.Server._evaluate_loss=staticmethod(loss)
    native_init=recipe.FLRecipe.__init__
    def init(runner,*args,**kwargs):
        value=native_init(runner,*args,**kwargs)
        m.HOLDER['runner']=runner
        return value
    recipe.FLRecipe.__init__=init


def self_test():
    m.self_test()
    import torch
    from types import SimpleNamespace
    from torch.utils.data import DataLoader,TensorDataset,SubsetRandomSampler
    lines=ast.parse((p.PROJECT/'roles/server.py').read_text())
    server=next(n for n in lines.body if isinstance(n,ast.ClassDef) and n.name=='Server')
    fn=copy.deepcopy(next(n for n in server.body if isinstance(n,ast.FunctionDef) and n.name=='_evaluate_loss'))
    fn.decorator_list=[]
    scope=dict(torch=torch,common_params=SimpleNamespace(device='cpu'))
    exec(compile(ast.fix_missing_locations(ast.Module(body=[fn],type_ignores=[])),'native_evaluate_loss','exec'),scope)
    native=scope['_evaluate_loss']
    model=torch.nn.Sequential(torch.nn.Linear(4,8),torch.nn.BatchNorm1d(8),torch.nn.ReLU(),torch.nn.Linear(8,3))
    loader=DataLoader(TensorDataset(torch.randn(12,4),torch.arange(12)%3),batch_size=4,
        sampler=SubsetRandomSampler(list(range(12))))
    before=rng_save(torch)
    captured={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
    assert rng_digest(before)==rng_digest(rng_save(torch))
    loss=native(model,loader)
    assert state_digest(model.state_dict())==state_digest(captured)
    post=rng_save(torch)
    counts=[]
    try:
        replica=copy.deepcopy(model)
        for _ in range(5):
            rng_restore(torch,before)
            counter=m.counter_class()()
            with counter:value=native(replica,loader)
            assert value==loss and counter.total>0
            counts.append(counter.total)
        assert len(set(counts))==1
        assert state_digest(replica.state_dict())==state_digest(captured)
    finally:rng_restore(torch,post)
    assert rng_digest(post)==rng_digest(rng_save(torch))
    report=m.read(BASE/'preflight.json')
    report.update(replay_self_test='passed',exact_loss_match=True,model_unchanged=True,
        rng_capture_no_side_effects=True,rng_restore_exact=True,replay_flops=counts,
        replay_script_sha256=p.sha(Path(__file__)),protocol=CONTRACT)
    p.dump(BASE/'preflight.json',report)
    print('[ReplayPreflightPassed]',flush=True)


m.ClientMeter=ReplayMeter
m.install_hooks=install_hooks


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Measure one FedLAW round and its labeled loss-energy replay')
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--self-test', action='store_true')
    mode.add_argument('--worker', choices=('FedLAW',))
    parser.add_argument('--gpu', type=int, default=m.GPU)
    args = parser.parse_args()
    m.GPU = args.gpu
    CONTRACT['physical_gpu'] = args.gpu
    if args.self_test:
        self_test()
    else:
        m.run_worker('FedLAW')
