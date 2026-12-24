"""Autonomous bounded structural study + two long multi-seed MAPPO routes.

Rerun the identical command to resume checkpoints; never bypass hash checks.
No child uses a visible Windows console. Controller lock prevents duplicates.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor,as_completed
import ctypes
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import threading
import time
from experiments.training.train_mappo import atomic_json,source_hashes
from experiments.evaluation.long_learning_improvement import run as benchmark


def read(path,default=None):
    try:return json.loads(path.read_text(encoding='utf-8'))
    except FileNotFoundError:return default


def alive(pid):
    if os.name!='nt':
        try:os.kill(pid,0);return True
        except ProcessLookupError:return False
    kernel=ctypes.WinDLL('kernel32',use_last_error=True)
    kernel.OpenProcess.restype=ctypes.c_void_p
    handle=kernel.OpenProcess(0x1000,False,pid)
    if not handle:return ctypes.get_last_error()!=87  # access denied is not stale
    try:
        code=ctypes.c_ulong()
        if not kernel.GetExitCodeProcess(ctypes.c_void_p(handle),ctypes.byref(code)):return True
        return code.value==259
    finally:kernel.CloseHandle(ctypes.c_void_p(handle))


def clear_stale_child_lock(folder,root):
    lock=(folder/'runner.lock').resolve()
    if not lock.is_relative_to(root):raise ValueError('Lock outside output root')
    if lock.exists():
        pid=int(lock.read_text().strip())
        if alive(pid):raise ValueError(f'Child {pid} still active; not resuming twice')
        lock.unlink()  # one verified stale file, not a recursive deletion


def command(root,variant,seed,args):
    folder=root/'training'/f'{variant}_seed{seed}'
    cmd=[sys.executable,'-u','-B','-m','experiments.training.train_mappo','--out',str(folder),
         '--ruleset','v0.3','--seed',str(seed),'--steps',str(args.steps),'--opponent','fixed',
         '--threads','1','--eval-every',str(args.eval_every),'--eval-pairs',str(args.eval_pairs),
         '--final-pairs',str(args.final_pairs),'--validation-seed',str(103000000+getattr(args,'seed_offset',0)),'--test-seed',str(103100000+getattr(args,'seed_offset',0)),
         '--validation-opponents','fixed','--final-opponents','fixed','--save-best-validation',
         '--save-evaluation-rows','--archive-full']
    if variant=='warm':
        cmd+=['--init-actor',str(root/f'imitation/seed{seed}/actor_best.pt'),
              '--expert-policy','fixed','--expert-coef','.1','--expert-decay-steps',str(max(1,args.steps//4)),
              '--choice-only-actor','--learning-rate','0.00015','--learning-rate-final','0.00003',
              '--entropy','.01','--entropy-final','.001']
    return folder,cmd


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--steps',type=int,default=2000000);p.add_argument('--seeds',type=int,nargs='+',default=[733,811,907])
    p.add_argument('--seed-offset',type=int,default=0)
    p.add_argument('--workers',type=int,default=2);p.add_argument('--demo-games',type=int,default=2000)
    p.add_argument('--demo-validation-games',type=int,default=200);p.add_argument('--demo-epochs',type=int,default=12)
    p.add_argument('--demo-batches',type=int,default=200);p.add_argument('--eval-every',type=int,default=100000)
    p.add_argument('--eval-pairs',type=int,default=50);p.add_argument('--final-pairs',type=int,default=100)
    p.add_argument('--benchmark-pairs',type=int,default=100);p.add_argument('--prob-screen-pairs',type=int,default=50)
    p.add_argument('--prob-validation-pairs',type=int,default=100);p.add_argument('--prob-test-pairs',type=int,default=200)
    a=p.parse_args();workspace=Path(__file__).resolve().parents[2];root=a.out.resolve()
    budgets=[v for k,v in vars(a).items() if isinstance(v,int) and k!='seed_offset']
    if not root.is_relative_to(workspace) or min(budgets)<1 or len(set(a.seeds))!=len(a.seeds) or a.seed_offset<0:p.error('Invalid output/budgets/seeds')
    root.mkdir(parents=True,exist_ok=True);(root/'logs').mkdir(exist_ok=True)
    for name in ('jobs','commands'): (root/name).mkdir(exist_ok=True)
    hashes=source_hashes()
    for name in ('experiments/evaluation/structural_probability_study.py','experiments/evaluation/long_learning_improvement.py',
                 'experiments/evaluation/v03_multiseed_benchmark.py','experiments/evaluation/expanded_baselines.py',
                 'experiments/evaluation/probability_fixed_diagnosis.py','experiments/tuning/screen_tactical_fixed.py',
                 'experiments/tuning/tune_delayed_fixed.py'):
        hashes[name]=hashlib.sha256((workspace/name).read_bytes()).hexdigest()
    baseline={}
    for seed in a.seeds:
        path=workspace/f'generated_data/v03_multiseed_longrun_20261220/mappo_seed{seed}/actor_best_validation.pt'
        if not path.is_file():raise FileNotFoundError(path)
        baseline[str(seed)]=hashlib.sha256(path.read_bytes()).hexdigest()
    identity=dict(config={k:v for k,v in vars(a).items() if k!='out'},source_sha256=hashes,baseline_sha256=baseline)
    manifest=root/'manifest.json'
    if manifest.exists():
        if read(manifest)!=identity:raise ValueError('Controller source/config mismatch')
    else:
        for name in hashes:
            dest=root/'source_snapshot'/name;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(workspace/name,dest)
        (root/'baseline').mkdir(exist_ok=True)
        for seed in a.seeds:
            shutil.copyfile(workspace/f'generated_data/v03_multiseed_longrun_20261220/mappo_seed{seed}/actor_best_validation.pt',root/f'baseline/seed{seed}.pt')
        atomic_json(manifest,identity)
    import msvcrt
    lock=(root/'controller.lock').open('a+b')
    if lock.seek(0,2)==0:lock.write(b'0');lock.flush()
    lock.seek(0);msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
    active={};guard=threading.Lock();started=time.perf_counter()
    stage='initialization';failures=[]
    def status(state,error=None):
        tasks={}
        for variant in ('long','warm'):
            for seed in a.seeds:
                tasks[f'{variant}_seed{seed}']=read(root/f'training/{variant}_seed{seed}/status.json',dict(status='queued'))
        atomic_json(root/'status.json',dict(status=state,stage=stage,pid=os.getpid(),elapsed_session_seconds=time.perf_counter()-started,
                    active=dict(active),training=tasks,probability=read(root/'probability/status.json'),imitation=read(root/'imitation/status.json'),error=error))
    def child(name,cmd,folder,training=False):
        if read(folder/'status.json',{}).get('status')=='complete':return
        if training and (folder/'latest.pt').exists():
            clear_stale_child_lock(folder,root);cmd=cmd+['--resume']
        atomic_json(root/'commands'/f'{name}.json',dict(command=cmd,cwd=str(workspace)))
        with (root/'logs'/f'{name}.log').open('a',encoding='utf-8') as log:
            process=subprocess.Popen(cmd,cwd=workspace,stdout=log,stderr=subprocess.STDOUT,
                creationflags=subprocess.CREATE_NO_WINDOW if os.name=='nt' else 0,
                env=dict(os.environ,PYTHONUTF8='1',PYTHONUNBUFFERED='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1'))
            with guard:active[name]=process.pid
            while process.poll() is None:
                with guard:status('running')
                time.sleep(10)
            code=process.wait()
        with guard:active.pop(name,None)
        result=read(folder/'status.json',{})
        ok=code==0 and result.get('status')=='complete'
        if training:ok=ok and result.get('steps',0)>=a.steps and (folder/'best_validation_evaluation.json').exists()
        atomic_json(root/'jobs'/f'{name}.json',dict(returncode=code,state=result,passed=ok))
        if not ok:raise RuntimeError(f'{name} failed; see logs/{name}.log')
    try:
        stage='probability_structure'
        child('probability',[sys.executable,'-u','-B','-m','experiments.evaluation.structural_probability_study','--out',str(root/'probability'),
            '--screen-pairs',str(a.prob_screen_pairs),'--validation-pairs',str(a.prob_validation_pairs),'--test-pairs',str(a.prob_test_pairs),
            '--workers',str(a.workers),'--seed-offset',str(a.seed_offset)],root/'probability')
        stage='imitation_initialization'
        child('imitation',[sys.executable,'-u','-B','-m','experiments.training.warmstart_v03','--out',str(root/'imitation'),
            '--games',str(a.demo_games),'--validation-games',str(a.demo_validation_games),'--epochs',str(a.demo_epochs),
            '--batches',str(a.demo_batches),'--seed-offset',str(a.seed_offset),'--seeds',*map(str,a.seeds)],root/'imitation')
        stage='long_mappo_training'
        with ThreadPoolExecutor(max_workers=a.workers) as pool:
            futures={}
            for seed in a.seeds:
                for variant in ('long','warm'):
                    folder,cmd=command(root,variant,seed,a)
                    futures[pool.submit(child,f'{variant}_seed{seed}',cmd,folder,True)]=f'{variant}_seed{seed}'
            for future in as_completed(futures):
                try:future.result()
                except Exception as exc:failures.append(dict(job=futures[future],error=repr(exc)))
        if failures:raise RuntimeError(str(failures))
        stage='independent_benchmark';status('running')
        benchmark(root,a.seeds,a.benchmark_pairs,a.workers,hashes,a.seed_offset)
        if any(hashlib.sha256((workspace/n).read_bytes()).hexdigest()!=h for n,h in hashes.items()):raise RuntimeError('Source changed during study')
        stage='complete'
        atomic_json(root/'audit.json',dict(passed=True,sources_unchanged=True,seeds=a.seeds,
            training_steps_per_route=a.steps*len(a.seeds),test_checkpoint_selection=False))
        status('complete')
    except BaseException as exc:
        status('failed',repr(exc));raise
    finally:
        lock.seek(0);msvcrt.locking(lock.fileno(),msvcrt.LK_UNLCK,1);lock.close()


if __name__=='__main__':main()
