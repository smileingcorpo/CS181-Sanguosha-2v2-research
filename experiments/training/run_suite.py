"""Resumable multi-seed shared PPO critic-information experiment controller."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time
from .train_mappo import atomic_json


def render_curves(root):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    fig,ax=plt.subplots(figsize=(6.6,4.2))
    for mode,color,label in [('centralized','#2166ac','Global critic'),('local','#b2182b','Local critic')]:
        curves=[]
        for p in sorted(root.glob(f'{mode}_seed*/evaluations.jsonl')):
            rows=[json.loads(s) for s in p.read_text(encoding='utf-8').splitlines() if s]
            if rows:
                curves.append({r['steps']:r['win_rate'] for r in rows})
                ax.plot([r['steps']/1e6 for r in rows],[r['win_rate'] for r in rows],color=color,alpha=.18,lw=.9)
        if curves:
            common=sorted(set.intersection(*(set(c) for c in curves)))
            if common:
                values=np.array([[c[x] for x in common] for c in curves])
                mean=values.mean(0);std=values.std(0)
                xs=np.array(common)/1e6
                ax.plot(xs,mean,color=color,label=f'{label} (n={len(curves)})',lw=2)
                if len(curves)>1:ax.fill_between(xs,np.clip(mean-std,0,1),np.clip(mean+std,0,1),color=color,alpha=.13)
    ax.set(xlabel='Training decisions (million)',ylabel='Validation win rate',ylim=(0,1))
    ax.grid(alpha=.2);handles,_=ax.get_legend_handles_labels()
    if handles:ax.legend(frameon=False)
    fig.tight_layout()
    for suffix in ('png','pdf'):
        tmp=root/f'learning_curve.tmp.{suffix}'
        fig.savefig(tmp,dpi=180)
        tmp.replace(root/f'learning_curve.{suffix}')
    plt.close(fig)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--steps',type=int,default=1000000)
    p.add_argument('--seeds',type=int,nargs='+',default=[11,22,33])
    p.add_argument('--workers',type=int,default=2)
    p.add_argument('--eval-every',type=int,default=50000)
    p.add_argument('--eval-pairs',type=int,default=50)
    p.add_argument('--final-pairs',type=int,default=100)
    a=p.parse_args();a.out=a.out.resolve()
    if min(a.steps,a.workers,a.eval_every,a.eval_pairs,a.final_pairs)<=0 or len(set(a.seeds))!=len(a.seeds):p.error('Invalid suite settings')
    a.out.mkdir(parents=True,exist_ok=True)
    lock=a.out/'suite.lock'
    with lock.open('x',encoding='utf-8') as f:f.write(str(os.getpid()))
    jobs=[(mode,seed) for seed in a.seeds for mode in ('centralized','local')]
    processes={};guard=threading.Lock();failure=[]
    def run(mode,seed):
        name=f'{mode}_seed{seed}';out=a.out/name
        saved=json.loads((out/'status.json').read_text()) if (out/'status.json').exists() else {}
        if saved.get('status')=='complete' and saved.get('steps',0)>=a.steps:return name,0
        cmd=[sys.executable,'-B','-u','-m','experiments.training.train_mappo','--out',str(out),
             '--steps',str(a.steps),'--seed',str(seed),'--critic-mode',mode,'--eval-every',str(a.eval_every),
             '--eval-pairs',str(a.eval_pairs),'--final-pairs',str(a.final_pairs),'--threads','1']
        if (out/'latest.pt').exists():cmd+=['--resume']
        with (a.out/(name+'.log')).open('a',encoding='utf-8') as log:
            child=subprocess.Popen(cmd,stdout=log,stderr=subprocess.STDOUT,
                                   creationflags=subprocess.CREATE_NO_WINDOW if os.name=='nt' else 0)
            with guard:processes[name]=child
            rc=child.wait()
            with guard:processes.pop(name,None)
        return name,rc
    def status(state):
        rows={}
        for mode,seed in jobs:
            name=f'{mode}_seed{seed}';path=a.out/name/'status.json'
            rows[name]=json.loads(path.read_text()) if path.exists() else {'status':'queued','steps':0}
        atomic_json(a.out/'suite_status.json',{'status':state,'pid':os.getpid(),'runs':rows,'failures':failure,
                   'note':'3 seeds x global/local critics; unchanged Actor, opponent, reward and per-run budget'})
        lines=['# Shared PPO critic-information experiment','',f'Status: {state}',
               f'Target allied decisions per run: {a.steps}','', '| Run | Status | Decisions | Games |','|---|---|---:|---:|']
        lines += [f"| {name} | {r['status']} | {r.get('steps',0)} | {r.get('completed_training_games',0)} |" for name,r in rows.items()]
        (a.out/'STATUS.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    try:
        with ThreadPoolExecutor(max_workers=a.workers) as pool:
            futures={pool.submit(run,*job):job for job in jobs}
            while futures:
                for future in list(futures):
                    if future.done():
                        name,rc=future.result();del futures[future]
                        if rc:failure.append({'run':name,'returncode':rc})
                status('running');render_curves(a.out)
                if futures:time.sleep(30)
        status('failed' if failure else 'complete');render_curves(a.out)
        if failure:raise RuntimeError(f'Training runs failed: {failure}')
    except BaseException:
        with guard:
            for child in processes.values():
                if child.poll() is None:child.terminate()
        status('interrupted' if not failure else 'failed')
        raise
    finally:
        lock.unlink(missing_ok=True)


if __name__=='__main__':main()
