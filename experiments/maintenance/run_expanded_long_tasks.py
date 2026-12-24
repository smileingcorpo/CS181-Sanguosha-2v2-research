"""Run frozen v0.2 training controls and a resumable search study in parallel.

Run from a source snapshot. The queue records real exit codes; training checkpoints
and completed swapped-team match pairs survive interruption.
"""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
import argparse
import hashlib
import json
import os
import subprocess
import sys
import threading
import time
from experiments.evaluation.expanded_baselines import atomic_json


def read_json(path, default=None):
    try:return json.loads(Path(path).read_text(encoding='utf-8'))
    except FileNotFoundError:return default


def training_command(out, steps, seed, mode, resume=False):
    cmd=[sys.executable,'-B','-u','-m','experiments.training.train_mappo','--out',str(out),
         '--ruleset','v0.2','--steps',str(steps),'--seed',str(seed),'--critic-mode',mode,
         '--opponent','balanced','--threads','1','--n-envs','8','--horizon','128',
         '--eval-every','100000','--eval-pairs','50','--final-pairs','250']
    if resume:cmd.append('--resume')
    return cmd


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,required=True);p.add_argument('--steps',type=int,default=2000000)
    p.add_argument('--seeds',type=int,nargs='+',default=[11,22,33]);p.add_argument('--workers',type=int,default=2)
    p.add_argument('--pairs',type=int,default=100);p.add_argument('--search-workers',type=int,default=2)
    p.add_argument('--resume',action='store_true');a=p.parse_args();a.out=a.out.resolve()
    if min(a.steps,a.workers,a.pairs,a.search_workers)<1 or len(set(a.seeds))!=len(a.seeds):p.error('Invalid budgets/seeds')
    root=Path(__file__).resolve().parents[2];a.out.mkdir(parents=True,exist_ok=True)
    hashes={x.relative_to(root).as_posix():hashlib.sha256(x.read_bytes()).hexdigest()
            for folder in ('sgs2v2','experiments') for x in sorted((root/folder).rglob('*.py'))}
    config={k:v for k,v in vars(a).items() if k not in ('out','resume')}
    names=[(f'{mode}_seed{seed}',seed,mode) for seed in a.seeds for mode in ('centralized','local')]
    commands={name:training_command(a.out/'training'/name,a.steps,seed,mode) for name,seed,mode in names}
    search_cmd=[sys.executable,'-B','-u','-m','experiments.evaluation.expanded_search_study',
                '--out',str(a.out/'search'),'--pairs',str(a.pairs),'--seed','74200000',
                '--depths','1','2','3','4','--evaluators','hp_only','material','tactical',
                '--opponents','fixed','probability','--samples','2','--workers',str(a.search_workers)]
    commands['search_factorial']=search_cmd
    manifest=dict(config=config,source_root=str(root),source_sha256=hashes,commands=commands,
        training_decisions=a.steps*len(names),search_games=24*a.pairs*2,
        validation_seed=90000000,final_test_seed=95000000,
        note='3 paired seeds; only critic information differs. Terminal win reward. No wall-time cap. Fixed-budget search comparison, not equal-time comparison.')
    path=a.out/'manifest.json'
    if path.exists():
        if not a.resume or read_json(path)!=manifest:raise ValueError('Use --resume with original source/config')
    else:atomic_json(path,manifest)
    import msvcrt
    lock=(a.out/'queue.lock').open('a+b')
    if lock.seek(0,2)==0:lock.write(b'0');lock.flush()
    lock.seek(0);msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
    guard=threading.Lock();active={};outcomes={};started=time.perf_counter()
    (a.out/'logs').mkdir(exist_ok=True)
    def run(name,cmd,output,kind):
        saved=read_json(output/'status.json',{})
        previous=read_json(a.out/'job_results'/f'{name}.json',{})
        if previous.get('returncode')==0 and saved.get('status')=='complete':
            with guard:outcomes[name]=previous
            return previous
        retry=list(cmd)
        if kind=='training' and (output/'latest.pt').exists():
            # Stale exclusive-open locks are only removed after verifying the recorded PID is gone.
            stale=output/'runner.lock'
            if stale.exists():
                pid=int(stale.read_text(encoding='utf-8'))
                import ctypes
                handle=ctypes.windll.kernel32.OpenProcess(0x1000,False,pid)
                if handle:
                    ctypes.windll.kernel32.CloseHandle(handle)
                    raise RuntimeError(f'Training PID {pid} still exists; refusing duplicate run')
                if ctypes.windll.kernel32.GetLastError()==5:raise RuntimeError('Cannot verify stale training lock')
                target=stale.resolve()
                if not target.is_relative_to(a.out):raise ValueError('Lock outside experiment root')
                target.unlink()
            retry.append('--resume')
        if kind=='search' and (output/'manifest.json').exists():retry.append('--resume')
        start=datetime.now().astimezone().isoformat()
        atomic_json(a.out/'job_results'/f'{name}.json',dict(status='starting',command=retry,started=start))
        with (a.out/'logs'/f'{name}.log').open('a',encoding='utf-8') as log:
            child=subprocess.Popen(retry,cwd=root,stdout=log,stderr=subprocess.STDOUT,
                creationflags=subprocess.CREATE_NO_WINDOW if os.name=='nt' else 0,
                env=dict(os.environ,PYTHONUTF8='1',PYTHONUNBUFFERED='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1'))
            with guard:active[name]=dict(pid=child.pid,output=str(output),kind=kind,started=start,command=retry)
            rc=child.wait()
        saved=read_json(output/'status.json',{})
        # A zero wrapper exit alone is insufficient evidence of a completed experiment.
        ok=rc==0 and saved.get('status')=='complete'
        if kind=='training':ok=ok and saved.get('steps',0)>=a.steps and (output/'final_evaluation.json').exists()
        if kind=='search':ok=ok and (read_json(output/'audit.json',{}) or {}).get('passed',False)
        result=dict(status='complete' if ok else 'failed',returncode=rc,pid=child.pid,started=start,
                    finished=datetime.now().astimezone().isoformat(),child_status=saved,command=retry)
        atomic_json(a.out/'job_results'/f'{name}.json',result)
        with guard:active.pop(name,None);outcomes[name]=result
        return result
    def training_lane():
        with ThreadPoolExecutor(max_workers=a.workers) as pool:
            futures=[pool.submit(run,name,cmd,a.out/'training'/name,'training') for name,cmd in commands.items() if name!='search_factorial']
            for future in futures:future.result()
        # Existing renderer explicitly aggregates across training seeds without selecting test checkpoints.
        from experiments.training.run_suite import render_curves
        render_curves(a.out/'training')
        rows=[]
        for name,seed,mode in names:
            final=read_json(a.out/'training'/name/'final_evaluation.json')
            if final:
                rows.extend(dict(seed=seed,critic_mode=mode,**r) for r in final['results'])
        atomic_json(a.out/'training'/'final_summary.json',dict(results=rows,
            note='Final checkpoints only; three training seeds are independent replicates. Validation does not select test checkpoints.'))
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        import numpy as np
        fig,ax=plt.subplots(figsize=(6.5,3.8))
        opponents=['balanced','aggressive','random']
        for mode,offset,label,color in [('centralized',-.1,'Global critic','#2166ac'),('local',.1,'Local critic','#b2182b')]:
            for i,opp in enumerate(opponents):
                values=[r['win_rate'] for r in rows if r['critic_mode']==mode and r['opponent']==opp]
                if not values:continue
                ax.scatter([i+offset]*len(values),values,color=color,alpha=.5,s=18)
                ax.errorbar([i+offset],[np.mean(values)],yerr=[np.std(values)],fmt='s',color=color,
                            capsize=4,label=label if i==0 else None)
        ax.set(xticks=range(3),xticklabels=['Probability','Aggressive','Random'],ylabel='Test win rate',ylim=(-.02,1.02))
        ax.grid(axis='y',alpha=.2);ax.legend(frameon=False);fig.tight_layout()
        for suffix in ('png','pdf'):fig.savefig(a.out/'training'/f'final_comparison.{suffix}',dpi=200)
        plt.close(fig)
    def save(state,error=None):
        with guard:running=dict(active);results=dict(outcomes)
        rows={}
        for name in commands:
            output=a.out/('search' if name=='search_factorial' else f'training/{name}')
            rows[name]=dict(read_json(output/'status.json',{'status':'queued'}),**({'process':running[name]} if name in running else {}))
        atomic_json(a.out/'status.json',dict(status=state,pid=os.getpid(),updated=datetime.now().astimezone().isoformat(),
            elapsed_seconds=time.perf_counter()-started,runs=rows,results=results,error=error))
        lines=['# Expanded-rule long tasks','',f'Status: {state}','','| Task | State | Progress |','|---|---|---|']
        for name,row in rows.items():
            progress=f"{row.get('completed_games',0)}/{row.get('target_games',0)} games" if name=='search_factorial' else f"{row.get('steps',0)}/{a.steps} decisions"
            lines.append(f"| {name} | {row['status']} | {progress} |")
        (a.out/'STATUS.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    try:
        with ThreadPoolExecutor(max_workers=2) as lanes:
            futures=[lanes.submit(training_lane),lanes.submit(run,'search_factorial',search_cmd,a.out/'search','search')]
            save('running')
            while not all(f.done() for f in futures):
                time.sleep(15);save('running')
            for future in futures:future.result()
        failed=[name for name,row in outcomes.items() if row['status']!='complete']
        save('failed' if failed else 'complete',{'failed_jobs':failed} if failed else None)
        if failed:raise RuntimeError(f'Failed jobs: {failed}')
    except BaseException as exc:
        save('failed',repr(exc));raise
    finally:
        lock.seek(0);msvcrt.locking(lock.fileno(),msvcrt.LK_UNLCK,1);lock.close()


if __name__=='__main__':main()