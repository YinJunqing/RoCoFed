"""Opt-in, isolated one-round server measurements of this project's code.

Original source, configuration, logs and samples stay read-only. Each run has
a pure-source snapshot and work directory. Measures Server.aggregate_updates.
"""
import argparse
import ast
import ctypes as C
import datetime
import hashlib
import json
import logging
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import threading
import time
import traceback

sys.dont_write_bytecode = True
import _runtime as runtime
PROJECT = runtime.PROJECT
BASE = runtime.output_root('stage2')
DATA = runtime.dataset_root()
FOLDERS = ('agr_methods', 'attacks', 'data_utils', 'evaluation', 'fl_recipe',
           'models', 'param_managers', 'rectification', 'roles', 'utils')
DEFENSES = ('multi_krum', 'bulyan', 'fltrust', 'FedRoLA_LASI', 'FedRoLA_PCSI', 'lasa', 'RoCoFed')
PROFILES = {
    'cifar10': dict(n_clients=250, n_participants=50, num_classes=10, im_dim=(32,32),
        train_batch_size=32, local_lr_decay=0.99, checkpoint_round=24, train_syn_epochs=700,
        checkpoint=runtime.checkpoint_root('cifar10', PROJECT/'fl_recipe/saved_results/cifar10/epoch700/Static_LabFlp/FedIDM/seed_19491001/drcl_0.5/round_24')),
    'cifar100': dict(n_clients=50, n_participants=50, num_classes=20, seed=302561,
        im_dim=(32,32), train_batch_size=32, local_lr_decay=0.99, train_syn_epochs=700,
        checkpoint_round=19,
        checkpoint=runtime.checkpoint_root('cifar100', PROJECT/'fl_recipe/saved_results/cifar100/epoch700/Static_LabFlp/FedIDM/seed_302561/drcl_0.5/round_19')),
    'tinyimagenet': dict(n_clients=20, n_participants=20, num_classes=50, im_dim=(64,64),
        train_batch_size=16, local_lr_decay=0.98, checkpoint_round=22, train_syn_epochs=500,
        checkpoint=runtime.checkpoint_root('tinyimagenet', PROJECT/'reference_inputs/tinyimagenet')),
}

def now():
    return datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat()

def dump(path, obj):
    temp = path.with_suffix(path.suffix+'.tmp')
    temp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    temp.replace(path)

def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(2**20), b''):
            h.update(chunk)
    return h.hexdigest()

def code_files(directory):
    for d, dirs, files in os.walk(directory):
        dirs[:] = [x for x in dirs if x not in {'__pycache__', '.git', 'log', 'saved_results',
                   'results', 'experiment_runs', 'stage1_sensitivity_20261018', 'weight_lr005_20261105'}
                   and not x.startswith('saved_results')]
        for name in files:
            if name.endswith('.py'):
                yield Path(d)/name

def fingerprint():
    return {str(p.relative_to(PROJECT)):sha(p) for folder in FOLDERS for p in code_files(PROJECT/folder)}

def log_inventory():
    result = {}
    for folder in (PROJECT/'log', PROJECT/'experiment_runs'):
        for d, dirs, files in os.walk(folder):
            dirs[:] = [x for x in dirs if x not in {'saved_results','__pycache__'}]
            for name in files:
                if name.endswith(('.log','.out','.json')):
                    p = Path(d)/name
                    s = p.stat()
                    result[str(p)] = dict(size=s.st_size, mtime_ns=s.st_mtime_ns)
    return result

def defaults(path):
    tree = ast.parse(path.read_text())
    result = {}
    for n in ast.walk(tree):
        if isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute) and n.func.attr=='add_argument' and n.args and isinstance(n.args[0],ast.Constant):
            value = next((k.value for k in n.keywords if k.arg=='default'),None)
            if value is not None:
                key = n.args[0].value.removeprefix('--')
                try:
                    result[key] = ast.literal_eval(value)
                except ValueError:
                    if key != 'dataset_path' or ast.unparse(value) != 'str(dataset_root())':
                        raise
                    result[key] = str(DATA)
    return result

def replace_defaults(path, overrides):
    text = path.read_text()
    lines = text.splitlines(keepends=True)
    offsets = [0]
    for line in lines:
        offsets.append(offsets[-1]+len(line))
    found, changes = set(), []
    for n in ast.walk(ast.parse(text)):
        if not (isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute) and n.func.attr=='add_argument' and n.args and isinstance(n.args[0],ast.Constant)):
            continue
        key = n.args[0].value.removeprefix('--')
        if key not in overrides:
            continue
        v = next(k.value for k in n.keywords if k.arg=='default')
        changes.append((offsets[v.lineno-1]+v.col_offset, offsets[v.end_lineno-1]+v.end_col_offset,repr(overrides[key])))
        found.add(key)
    assert found==set(overrides),(found,set(overrides))
    for a,b,value in sorted(changes,reverse=True):
        text = text[:a]+value+text[b:]
    ast.parse(text)
    path.write_text(text)

class ProcInfo(C.Structure):
    # Local CUDA nvml.h: nvmlProcessInfo_t used by *_v3 APIs.
    _fields_ = [('pid',C.c_uint),('usedGpuMemory',C.c_ulonglong),
                ('gpuInstanceId',C.c_uint),('computeInstanceId',C.c_uint)]

class Nvml:
    def __init__(self, gpu):
        self.lib = C.CDLL('libnvidia-ml.so.1')
        self.check(self.lib.nvmlInit_v2())
        self.handle = C.c_void_p()
        self.check(self.lib.nvmlDeviceGetHandleByIndex_v2(gpu,C.byref(self.handle)))
        self.gpu = gpu
    def check(self, code):
        if code != 0:
            raise RuntimeError(f'NVML error {code}')
    def energy(self):
        value = C.c_ulonglong()
        self.check(self.lib.nvmlDeviceGetTotalEnergyConsumption(self.handle,C.byref(value)))
        return value.value
    def processes(self):
        rows = []
        for kind, name in [('C','nvmlDeviceGetComputeRunningProcesses_v3'),('G','nvmlDeviceGetGraphicsRunningProcesses_v3')]:
            for retry in range(4):
                count = C.c_uint(1024)
                arr = (ProcInfo*1024)()
                code = getattr(self.lib,name)(self.handle,C.byref(count),arr)
                if code==7:
                    continue
                self.check(code)
                rows.extend(dict(pid=int(arr[i].pid),kind=kind,memory_bytes=int(arr[i].usedGpuMemory)) for i in range(count.value))
                break
            else:
                raise RuntimeError('GPU process list changed too rapidly')
        return rows

def gpu_snapshot():
    import xml.etree.ElementTree as E
    tree = E.fromstring(subprocess.check_output(['nvidia-smi','-q','-x'],text=True))
    rows = []
    for g in tree.findall('gpu'):
        rows.append(dict(gpu=int(g.findtext('minor_number')),uuid=g.findtext('uuid'),name=g.findtext('product_name'),
            free_mib=int(g.findtext('fb_memory_usage/free').split()[0]), display_active=g.findtext('display_active'),
            processes=[dict(pid=int(p.findtext('pid')),kind=p.findtext('type'),name=p.findtext('process_name'),memory=p.findtext('used_memory'))
                       for p in g.findall('processes/process_info')]))
    return rows

class ExclusiveGuard:
    def __init__(self, nvml):
        self.nvml = nvml
        self.pid = os.getpid()
        self.stop = threading.Event()
        self.errors, self.foreign = [], []
        self.samples, self.max_gap_s, self.last = 0, 0., None
        self.phase = 'initialization'
        self.check()
        self.thread = threading.Thread(target=self.loop,daemon=True)
        self.thread.start()
    def check(self):
        t = time.perf_counter()
        if self.last is not None:
            self.max_gap_s=max(self.max_gap_s,t-self.last)
        self.last=t
        self.samples+=1
        rows=[r for r in self.nvml.processes() if r['pid']!=self.pid]
        if rows:
            self.foreign.append(dict(time=now(),phase=self.phase,processes=rows))
        return rows
    def loop(self):
        while not self.stop.wait(0.02):
            try:
                self.check()
            except Exception as e:
                self.errors.append(repr(e))
    def require_clean(self):
        self.check()
        if self.foreign or self.errors:
            raise RuntimeError('Not an observed exclusive GPU run; preserve attempt but discard metrics')
    def finish(self):
        self.stop.set(); self.thread.join(timeout=5)
        self.check()
        return dict(foreign_observations=self.foreign,monitor_errors=self.errors,samples=self.samples,
                    polling_interval_s=0.02,max_gap_s=self.max_gap_s,
                    valid=not self.foreign and not self.errors,
                    qualification='Observed isolation, not an OS-enforced reservation. Processes shorter than polling gaps may be missed.')

def prepare(root,dataset,defense):
    runtime.require_directory(DATA, 'Dataset')
    cfg=PROFILES[dataset]
    seed=cfg.get('seed',19491001)
    source,work=root/'source',root/'work'
    work.mkdir()
    for folder in FOLDERS:
        for p in code_files(PROJECT/folder):
            dest=source/p.relative_to(PROJECT)
            dest.parent.mkdir(parents=True,exist_ok=True)
            shutil.copy2(p,dest)
    replace_defaults(source/'param_managers/common_params.py',dict(
        n_clients=cfg['n_clients'],n_participants=cfg['n_participants'],device='cuda:0',device_ids='0',
        defense_method=defense,data_attack_method='Static_LabFlp',model_attack_method='min_max',
        attack_mode='fix_frequency',attack_frequency=1,stage_num=2))
    replace_defaults(source/'param_managers/data_related_params.py',dict(
        dataset=dataset,num_classes=cfg['num_classes'],seed=seed,dirichlet_alpha=0.5,dataset_path=str(DATA)))
    # Preserve this project's stage2 defense hyperparameters. Only dataset-related
    # settings / checkpoint provenance are selected for the requested dataset.
    replace_defaults(source/'param_managers/RoCoFed_params.py', {k:cfg[k] for k in
        ('im_dim','train_batch_size','local_lr_decay','train_syn_epochs')})
    recipe=source/'fl_recipe/fl_recipe.py'
    text=recipe.read_text()
    anchor='for current_round in range(1, common_params.total_rounds + 1):'
    assert text.count(anchor)==1
    text=text.replace(anchor,'for current_round in range(1, 2):')
    ast.parse(text); recipe.write_text(text)
    compatibility=[]
    if defense.startswith('FedRoLA_'):
        path=source/'agr_methods/FedRoLA.py'
        text=path.read_text()
        if 'from torch.nn import functional as F' not in text:
            text='from torch.nn import functional as F\n'+text
            ast.parse(text);path.write_text(text)
            compatibility.append('Snapshot only: missing torch.nn.functional F import, same compatibility as earlier suite')
    artifacts=[]
    if defense=='RoCoFed':
        rnd=cfg['checkpoint_round']
        for sub in ('global_model','window_data'):
            name=f'{sub}_round_{rnd}.pt'
            origin=(cfg['checkpoint']/sub/name if dataset!='tinyimagenet' else cfg['checkpoint']/name)
            if not origin.is_file():
                raise FileNotFoundError(f'Missing paired Stage1 input: {origin}. '
                    f'Set ROCOFED_{dataset.upper()}_CHECKPOINT_ROOT; no substitute inputs are used.')
            dest=work/f'saved_results/{dataset}/epoch{cfg["train_syn_epochs"]}/Static_LabFlp/FedIDM/seed_{seed}/drcl_0.5/round_{rnd}'/sub/name
            dest.parent.mkdir(parents=True,exist_ok=True)
            dest.symlink_to(origin)
            artifacts.append(dict(path=str(origin),sha256=sha(origin)))
    dump(root/'snapshot.json',dict(project=str(PROJECT),source_fingerprint=fingerprint(),
        compatibility=compatibility,artifacts=artifacts,
        scientific_policy='Keep project algorithm and stage2 hyperparameters, dataset-specific dimensions/config only; one executed round, original total_rounds schedule.'))
    return source,work,artifacts

def install_write_audit(root):
    paths=set()
    def verify(p):
        if not isinstance(p,(str,bytes,os.PathLike)):
            return
        resolved=Path(os.fsdecode(p)).resolve()
        if resolved==Path('/dev/null'):
            return
        if resolved!=root and root not in resolved.parents:
            raise PermissionError(f'Write escaped independent run directory: {resolved}')
        paths.add(str(resolved))
    def audit(event,args):
        if event=='open':
            p,mode,flags=args
            if (mode and any(c in mode for c in 'wax+')) or (isinstance(flags,int) and flags&(os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC)):
                verify(p)
        elif event in ('os.mkdir','os.remove','os.rmdir','os.chmod','os.utime'):
            verify(args[0])
        elif event=='os.rename':
            verify(args[0]);verify(args[1])
        elif event in ('os.link','os.symlink'):
            verify(args[1])
    sys.addaudithook(audit)
    return paths

def run_one(root,dataset,defense,gpu):
    runtime.require_gpu(gpu_snapshot(), gpu)
    root.mkdir(parents=True)
    nvml=Nvml(gpu)
    if nvml.processes():
        raise RuntimeError('Admission refused: GPU has other compute or graphics processes')
    guard=ExclusiveGuard(nvml)
    try:
        source,work,artifacts=prepare(root,dataset,defense)
        os.chdir(work)
        os.environ.update(CUDA_VISIBLE_DEVICES=str(gpu),PYTORCH_ALLOC_CONF='expandable_segments:True',
            ROCOFED_LOG_DIR=str(root/'logs'),
            TMPDIR=str(root/'tmp'),MPLCONFIGDIR=str(root/'cache/matplotlib'),XDG_CACHE_HOME=str(root/'cache'),
            TORCH_HOME=str(root/'cache/torch'),CUDA_CACHE_PATH=str(root/'cache/cuda'),TRITON_CACHE_DIR=str(root/'cache/triton'))
        (root/'tmp').mkdir()
        sys.path[:0]=[str(source/'fl_recipe'),str(source)]
        sys.argv=['stage2_independent_overhead']
        writes=install_write_audit(root)
        import random
        import numpy as np
        import torch
        torch.cuda.set_device(0)
        seed=PROFILES[dataset].get('seed',19491001)
        random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
        import fl_recipe as recipe
        from param_managers.common_params import common_params
        from param_managers.data_related_params import dataset_related_params
        from param_managers.RoCoFed_params import RoCoFed_params
        from param_managers.client_params import client_params
        from param_managers.fltrust_params import fltrust_params
        nvml.energy()
        guard.require_clean()
        manifest=dict(dataset=dataset,defense=defense,gpu=gpu,pid=os.getpid(),started=now(),
            gpu_name=torch.cuda.get_device_name(0),torch=torch.__version__,cuda=torch.version.cuda,
            common=vars(common_params),dataset_params=vars(dataset_related_params),rocofed=RoCoFed_params,
            client=dict(client_params),fltrust=vars(fltrust_params),artifacts=artifacts,
            source_project=str(PROJECT),executed_rounds=[1],allocator_limit_mib=None,
            scope='Server.aggregate_updates, including defense dispatch, algorithm and applying update; excludes initialization, local training, attack construction, final evaluation.',
            runtime='CUDA synchronize, perf_counter seconds, CUDA synchronize',
            peak='Absolute per-process torch.cuda.max_memory_allocated / 2**30 GiB; not whole-device use, not total process use.',
            energy='NVML cumulative GPU mJ delta /1000 J. Board energy including idle, excludes CPU/RAM; only valid on observed isolated GPU.',
            isolation='No foreign compute or graphics PID at admission; NVML monitoring every 20 ms. Not an OS-enforced reservation.')
        dump(root/'manifest.json',manifest)
        measured=[]
        original=recipe.Server.aggregate_updates
        def timed(server,updates,*args,**kwargs):
            assert not measured and server.current_round==1
            assert updates.shape[0]==PROFILES[dataset]['n_participants']
            expected=sum(cid in server.adversary_list for cid in server.participants)
            assert server.current_round in server.attack_rounds and len(server.mal_list)==expected>0
            guard.require_clean();guard.phase='server_aggregation'
            details=dict(round=1,updates_shape=list(updates.shape),n_malicious=expected)
            torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats()
            baseline=torch.cuda.memory_allocated()
            e0=nvml.energy();t0=time.perf_counter()
            value=original(server,updates,*args,**kwargs)
            torch.cuda.synchronize()
            duration=time.perf_counter()-t0;e1=nvml.energy()
            assert e1>=e0
            guard.phase='evaluation';guard.require_clean()
            result=dict(details,runtime_s=duration,peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30,
                peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30,baseline_allocated_gib=baseline/2**30,
                peak_increment_gib=(torch.cuda.max_memory_allocated()-baseline)/2**30,
                energy_counter_start_mj=e0,energy_counter_end_mj=e1,raw_gpu_board_energy_j=(e1-e0)/1000,
                gpu_board_energy_j=(e1-e0)/1000 if e1>e0 else None,
                energy_counter_unresolved=(e1==e0),isolation_valid_so_far=True)
            measured.append(result)
            dump(root/'aggregation.json',result)
            line='[Stage2Overhead] '+json.dumps(result)
            logging.info(line);print(line,flush=True)
            return value
        recipe.Server.aggregate_updates=timed
        runner=recipe.FLRecipe();runner.fl_train()
        assert len(measured)==len(runner.results['test_err'])==len(runner.results['test_l'])==1
        guard.require_clean()
        result=dict(measured[0],status='complete',dataset=dataset,defense=defense,finished=now())
        for key in ('test_err','test_l'):
            v=float(runner.results[key][0]);result[key]=v if math.isfinite(v) else None
        result['evaluation_finite']=all(result[k] is not None for k in ('test_err','test_l'))
        dump(root/'result.json',result)
        dump(root/'write_audit.json',dict(all_python_writes_inside_run_root=True,paths=sorted(writes)))
    finally:
        isolation=guard.finish()
        dump(root/'isolation.json',isolation)
        if not isolation['valid']:
            if (root/'result.json').exists():
                (root/'result.json').rename(root/'invalid_result.json')
            raise RuntimeError('Foreign GPU process/monitor error detected; this attempt is invalid')

def validate():
    import torch
    report=dict(time=now(),python=sys.executable,torch=torch.__version__,cuda=torch.version.cuda,
                source_fingerprint=fingerprint(),gpus=gpu_snapshot(),profiles={})
    for dataset,cfg in PROFILES.items():
        rnd=cfg['checkpoint_round']
        files={}
        for sub in ('global_model','window_data'):
            name=f'{sub}_round_{rnd}.pt'
            path=cfg['checkpoint']/sub/name if dataset!='tinyimagenet' else cfg['checkpoint']/name
            if not path.is_file():
                raise FileNotFoundError(f'Missing paired Stage1 input: {path}. '
                    f'Set ROCOFED_{dataset.upper()}_CHECKPOINT_ROOT.')
            value=torch.load(path,map_location='cpu',weights_only=False)
            if sub=='window_data':
                assert isinstance(value,tuple) and len(value)==2
                assert tuple(value[0].shape[1:])==(3,*cfg['im_dim']) and len(value[0])==len(value[1])
                detail=dict(shapes=[list(v.shape) for v in value],classes=int(value[1].unique().numel()))
            else:
                detail=dict(last_keys={k:list(v.shape) for k,v in list(value.items())[-2:]})
            files[sub]=dict(path=str(path),sha256=sha(path),**detail)
        report['profiles'][dataset]=dict(files=files)
    for row in report['gpus']:
        gpu = row['gpu']
        n=Nvml(gpu)
        report['gpus'][gpu]['nvml_processes']=n.processes()
        report['gpus'][gpu]['nvml_energy_mj']=n.energy()
    BASE.mkdir(parents=True, exist_ok=True)
    dump(BASE/'preflight.json',report)
    print(json.dumps(dict(profiles=report['profiles'],gpus=report['gpus']),indent=2),flush=True)


def import_check(root,dataset):
    # CPU-only dependency/path test; not a measured round or training result.
    root.mkdir(parents=True)
    source,work,artifacts=prepare(root,dataset,'RoCoFed')
    os.chdir(work)
    os.environ.update(CUDA_VISIBLE_DEVICES='',TMPDIR=str(root/'tmp'),
        ROCOFED_LOG_DIR=str(root/'logs'),
        MPLCONFIGDIR=str(root/'cache/matplotlib'),XDG_CACHE_HOME=str(root/'cache'),
        TORCH_HOME=str(root/'cache/torch'))
    (root/'tmp').mkdir()
    sys.path[:0]=[str(source/'fl_recipe'),str(source)]
    sys.argv=['stage2_import_check']
    writes=install_write_audit(root)
    import fl_recipe as recipe
    assert hasattr(recipe,'FLRecipe') and hasattr(recipe.Server,'aggregate_updates')
    dump(root/'import_check.json',dict(status='complete',dataset=dataset,
        gpu_training_executed=False,all_python_writes_inside_run_root=True,paths=sorted(writes)))
    print('[ImportCheckComplete]',dataset,flush=True)

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Measure one native Stage2 server round')
    parser.add_argument('--validate', action='store_true')
    parser.add_argument('--import-check', action='store_true')
    parser.add_argument('--root', type=Path)
    parser.add_argument('--dataset', choices=PROFILES)
    parser.add_argument('--defense', choices=DEFENSES)
    parser.add_argument('--gpu', type=int, default=runtime.gpu_index())
    args = parser.parse_args()
    if args.validate:
        validate()
    else:
        if args.root is None or args.dataset is None:
            parser.error('--root and --dataset are required')
        if not args.import_check and args.defense is None:
            parser.error('--defense is required for a measured round')
        root = args.root.expanduser().resolve()
        assert BASE.resolve() in root.parents
        if args.import_check:
            import_check(root, args.dataset)
        else:
            run_one(root, args.dataset, args.defense, args.gpu)
