"""Frozen, three-seed imitation-initialized MAPPO improvement ablation.

Preserves the original MAPPO baseline. Demonstration work and supervised loss
are explicitly counted as extra resources, not represented as pure MAPPO.
"""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from datetime import datetime
import argparse,hashlib,json,os,subprocess,sys,threading,time
from experiments.evaluation.expanded_baselines import atomic_json


def read(path,default=None):
    return json.loads(path.read_text(encoding='utf-8')) if path.exists() else default


def coefficient(step,start=.2,duration=500000):
    return start*max(0.,1.-step/duration)


def command(out,initial,seed,variant,steps,pairs,validation_pairs):
    cmd=[sys.executable,'-B','-u','-m','experiments.training.train_mappo','--out',str(out),
         '--ruleset','v0.2','--steps',str(steps),'--seed',str(seed),'--critic-mode','centralized',
         '--init-actor',str(initial),'--threads','1','--eval-every','100000',
         '--eval-pairs',str(validation_pairs),'--final-pairs',str(pairs),
         '--validation-opponents','balanced','fixed','aggressive','--final-opponents','balanced','fixed','aggressive','random',
         '--validation-seed','97000000','--test-seed','98000000',
         '--save-best-validation','--archive-full','--save-evaluation-rows']
    if variant=='anchored':cmd+=['--expert-coef','.2','--expert-decay-steps','500000']
    elif variant!='warmstart':raise ValueError('Unknown ablation')
    return cmd


def clear_verified_stale_lock(path,root):
    if not path.exists():return
    import ctypes
    from ctypes import wintypes
    kernel=ctypes.WinDLL('kernel32',use_last_error=True)
    kernel.OpenProcess.argtypes=[wintypes.DWORD,wintypes.BOOL,wintypes.DWORD];kernel.OpenProcess.restype=wintypes.HANDLE
    kernel.CloseHandle.argtypes=[wintypes.HANDLE];kernel.CloseHandle.restype=wintypes.BOOL
    handle=kernel.OpenProcess(0x1000,False,int(path.read_text()))
    if handle:
        kernel.CloseHandle(handle);raise RuntimeError('Existing training process is still alive')
    error=ctypes.get_last_error()
    if error!=87:raise RuntimeError(f'Cannot prove stale lock; Windows error {error}')
    target=path.resolve()
    if not target.is_relative_to(root.resolve()):raise ValueError('Lock outside experiment directory')
    target.unlink()


def final_report(root,seeds):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    rows=[]
    for path in sorted((root/'references').glob('*.json')):
        data=read(path)
        for result in data['results']:rows.append(dict(method=data['method'],seed=data['seed'],**result))
    for variant in ('warmstart','anchored'):
        for seed in seeds:
            for checkpoint,file in [('final','final_evaluation.json'),('selected','best_validation_evaluation.json')]:
                data=read(root/'training'/f'{variant}_seed{seed}'/file)
                for result in data['results']:rows.append(dict(method=f'{variant}_{checkpoint}',seed=seed,selected_step=data['steps'],**result))
    methods=['original_final','imitation_only','warmstart_final','warmstart_selected','anchored_final','anchored_selected']
    opponents=['balanced','fixed','aggressive','random'];aggregate=[]
    for method in methods:
        for opponent in opponents:
            samples=[r for r in rows if r['method']==method and r['opponent']==opponent]
            if len(samples)!=len(seeds):raise ValueError('Missing test replicate')
            aggregate.append(dict(method=method,opponent=opponent,seeds=len(samples),games=sum(r['games'] for r in samples),
                mean_win_rate=float(np.mean([r['win_rate'] for r in samples])),seed_std=float(np.std([r['win_rate'] for r in samples]))))
    # Hierarchical bootstrap over the paired training-seed and game-seed blocks.
    differences=[]
    def blocks(row):
        grouped={}
        for r in row['rows']:grouped.setdefault(r['seed'],{})[r['candidate_team']]=float(r['result']=='win')
        if any(set(v)!={0,1} for v in grouped.values()):raise ValueError('Missing swapped-team test row')
        return {k:(v[0]+v[1])/2 for k,v in grouped.items()}
    for method in methods[1:]:
        for opponent in opponents:
            arrays=[]
            for seed in seeds:
                candidate=blocks(next(r for r in rows if r['method']==method and r['seed']==seed and r['opponent']==opponent))
                baseline=blocks(next(r for r in rows if r['method']=='original_final' and r['seed']==seed and r['opponent']==opponent))
                if candidate.keys()!=baseline.keys():raise ValueError('Unmatched comparison seeds')
                arrays.append(np.array([candidate[k]-baseline[k] for k in sorted(candidate)]))
            rng=np.random.default_rng(20261215);estimates=[]
            for _ in range(3000):
                estimates.append(np.mean([rng.choice(arrays[i],len(arrays[i]),replace=True).mean() for i in rng.integers(0,len(arrays),len(arrays))]))
            differences.append(dict(method=method,opponent=opponent,difference=float(np.mean([a.mean() for a in arrays])),
                hierarchical_bootstrap95=np.quantile(estimates,[.025,.975]).tolist(),training_seeds=len(arrays)))
    atomic_json(root/'comparison.json',dict(aggregate=aggregate,paired_differences=differences,
        note='Common fresh test seeds; selection uses validation only. Demonstrations are extra work. Three training seeds limit confidence. Test is not used to choose the preferred variant.'))
    fig,axes=plt.subplots(1,3,figsize=(12,3.8),sharey=True)
    colors=['#777777','#e8a541','#2a9d8f','#155f55','#7997cd','#274c8e']
    labels=['Original','Imitation','Warm: final','Warm: selected','Anchor: final','Anchor: selected']
    for ax,opponent in zip(axes,['balanced','fixed','aggressive']):
        values=[next(r for r in aggregate if r['method']==m and r['opponent']==opponent) for m in methods]
        ax.bar(range(len(methods)),[v['mean_win_rate'] for v in values],yerr=[v['seed_std'] for v in values],color=colors,capsize=3)
        ax.set(xticks=range(len(methods)),xticklabels=labels,ylim=(0,1),title=f'Against {opponent}')
        ax.tick_params(axis='x',rotation=55);ax.grid(axis='y',alpha=.2)
    axes[0].set_ylabel('Test win rate');fig.tight_layout()
    for suffix in ('png','pdf'):fig.savefig(root/f'test_comparison.{suffix}',dpi=200)
    plt.close(fig)
    fig,ax=plt.subplots(figsize=(6.6,4))
    for variant,color in [('warmstart','#2a9d8f'),('anchored','#274c8e')]:
        curves=[]
        for seed in seeds:
            rows=[json.loads(x) for x in (root/'training'/f'{variant}_seed{seed}'/'evaluations.jsonl').read_text().splitlines() if x]
            curves.append({r['steps']:r['win_rate'] for r in rows})
            ax.plot([r['steps']/1e6 for r in rows],[r['win_rate'] for r in rows],color=color,alpha=.17)
        steps=sorted(set.intersection(*(set(c) for c in curves)))
        values=np.array([[c[t] for t in steps] for c in curves]);x=np.array(steps)/1e6
        ax.plot(x,values.mean(0),label=variant,color=color,lw=2)
        ax.fill_between(x,np.clip(values.mean(0)-values.std(0),0,1),np.clip(values.mean(0)+values.std(0),0,1),alpha=.13,color=color)
    ax.set(xlabel='RL decisions (million)',ylabel='Validation portfolio win rate',ylim=(0,1));ax.legend(frameon=False);ax.grid(alpha=.2);fig.tight_layout()
    for suffix in ('png','pdf'):fig.savefig(root/f'learning_curve.{suffix}',dpi=200)
    plt.close(fig)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--baseline-root',type=Path,required=True);p.add_argument('--steps',type=int,default=2000000)
    p.add_argument('--seeds',nargs='+',type=int,default=[11,22,33]);p.add_argument('--workers',type=int,default=2)
    p.add_argument('--games',type=int,default=1200);p.add_argument('--validation-games',type=int,default=150)
    p.add_argument('--imitation-epochs',type=int,default=20);p.add_argument('--test-pairs',type=int,default=100)
    p.add_argument('--validation-pairs',type=int,default=50);p.add_argument('--resume',action='store_true');a=p.parse_args();a.out=a.out.resolve()
    if min(a.steps,a.workers,a.games,a.validation_games,a.imitation_epochs,a.test_pairs,a.validation_pairs)<1:raise ValueError('Positive budgets required')
    root=Path(__file__).resolve().parents[2];a.out.mkdir(parents=True,exist_ok=True)
    original={f'original_seed{s}':a.baseline_root/f'centralized_seed{s}'/'actor_latest.pt' for s in a.seeds}
    from experiments.training.train_mappo import source_hashes
    config={k:v for k,v in vars(a).items() if k not in ('out','resume','baseline_root')}
    manifest=dict(config=config,source_sha256=source_hashes(),
        baseline_sha256={k:hashlib.sha256(v.read_bytes()).hexdigest() for k,v in original.items()},
        seed_splits=dict(train_demonstrations=76100000,validation_demonstrations=76200000,rl_validation=97000000,test=98000000),
        note='Baseline preserved. Warmstart = rule imitation + unchanged PPO; anchored adds annealed expert cross entropy. Only validation selects checkpoints; final checkpoints also tested.')
    path=a.out/'manifest.json'
    if path.exists():
        if not a.resume or read(path)!=manifest:raise ValueError('Resume requires identical source/config/models')
    else:atomic_json(path,manifest)
    import msvcrt
    lock=(a.out/'controller.lock').open('a+b')
    if lock.seek(0,2)==0:lock.write(b'0');lock.flush()
    lock.seek(0);msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
    guard=threading.Lock();processes={};results={};started=time.perf_counter();(a.out/'logs').mkdir(exist_ok=True)
    def save(state,error=None):
        with guard:active=dict(processes);completed=dict(results)
        tasks={}
        for variant in ('warmstart','anchored'):
            for seed in a.seeds:
                name=f'{variant}_seed{seed}';tasks[name]=read(a.out/'training'/name/'status.json',dict(status='queued',steps=0))
        atomic_json(a.out/'status.json',dict(status=state,pid=os.getpid(),updated=datetime.now().astimezone().isoformat(),
            elapsed_seconds=time.perf_counter()-started,pretraining=read(a.out/'imitation/status.json',{}),training=tasks,active=active,results=completed,error=error))
        lines=['# MAPPO improvement study','',f'Status: {state}','','| Run | State | Decisions |','|---|---|---:|']
        lines.extend(f"| {n} | {s['status']} | {s.get('steps',0)}/{a.steps} |" for n,s in tasks.items())
        (a.out/'STATUS.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    def run(name,cmd,out,training=False):
        if read(out/'status.json',{}).get('status')=='complete':return
        if training and (out/'latest.pt').exists():
            clear_verified_stale_lock(out/'runner.lock',a.out);cmd=cmd+['--resume']
        with (a.out/'logs'/f'{name}.log').open('a',encoding='utf-8') as log:
            child=subprocess.Popen(cmd,cwd=root,stdout=log,stderr=subprocess.STDOUT,
                creationflags=subprocess.CREATE_NO_WINDOW if os.name=='nt' else 0,
                env=dict(os.environ,PYTHONUTF8='1',PYTHONUNBUFFERED='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1'))
            with guard:processes[name]=dict(pid=child.pid,command=cmd)
            code=child.wait()
        state=read(out/'status.json',{});ok=code==0 and state.get('status')=='complete'
        if training:ok=ok and state.get('steps',0)>=a.steps and (out/'best_validation_evaluation.json').exists()
        result=dict(returncode=code,status='complete' if ok else 'failed',child_state=state)
        atomic_json(a.out/'job_results'/f'{name}.json',result)
        with guard:processes.pop(name,None);results[name]=result
        if not ok:raise RuntimeError(f'{name} failed: {code}; inspect log')
    def reference_tests():
        import torch
        from sgs2v2.agents.mappo.networks import Actor
        from experiments.training.evaluate import evaluate_actor
        from experiments.training.imitation_warmstart import accuracy
        torch.set_num_threads(1)
        diagnostic=[];validation=torch.load(a.out/'imitation/validation_demonstrations.pt',weights_only=True)
        for seed in a.seeds:
            for name,path in [('original_final',original[f'original_seed{seed}']),('imitation_only',a.out/'imitation'/f'seed{seed}'/'actor_best.pt')]:
                dest=a.out/'references'/f'{name}_seed{seed}.json'
                if dest.exists():continue
                payload=torch.load(path,map_location='cpu',weights_only=True);actor=Actor(payload['hidden'],2);actor.load_state_dict(payload['actor']);actor.eval()
                diagnostic.append(dict(method=name,seed=seed,teacher_agreement=accuracy(actor,validation)))
                evaluated=[evaluate_actor(actor,a.test_pairs,98000000,opponent=o,return_rows=True) for o in ('balanced','fixed','aggressive','random')]
                atomic_json(dest,dict(method=name,seed=seed,results=evaluated,model_sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
        if diagnostic:atomic_json(a.out/'teacher_agreement_diagnostic.json',dict(results=diagnostic,note='Teacher agreement is a diagnostic, not a win-rate objective. No test results select training settings.'))
    try:
        pre=[sys.executable,'-B','-u','-m','experiments.training.imitation_warmstart','--out',str(a.out/'imitation'),
             '--games',str(a.games),'--validation-games',str(a.validation_games),'--epochs',str(a.imitation_epochs),
             '--seeds',*[str(s) for s in a.seeds]]
        with ThreadPoolExecutor(max_workers=1) as pool:
            future=pool.submit(run,'imitation',pre,a.out/'imitation')
            while not future.done():save('pretraining');time.sleep(15)
            future.result()
        def train_lane():
            with ThreadPoolExecutor(max_workers=a.workers) as pool:
                futures=[]
                for seed in a.seeds:
                    for variant in ('warmstart','anchored'):
                        name=f'{variant}_seed{seed}';out=a.out/'training'/name
                        cmd=command(out,a.out/'imitation'/f'seed{seed}'/'actor_best.pt',seed,variant,a.steps,a.test_pairs,a.validation_pairs)
                        futures.append(pool.submit(run,name,cmd,out,True))
                for future in futures:future.result()
        with ThreadPoolExecutor(max_workers=2) as pool:
            futures=[pool.submit(train_lane),pool.submit(reference_tests)]
            while not all(f.done() for f in futures):save('running');time.sleep(15)
            for f in futures:f.result()
        final_report(a.out,a.seeds)
        if source_hashes()!=manifest['source_sha256']:raise RuntimeError('Training sources changed during experiment')
        if {k:hashlib.sha256(v.read_bytes()).hexdigest() for k,v in original.items()}!=manifest['baseline_sha256']:raise RuntimeError('Reference models changed during experiment')
        atomic_json(a.out/'audit.json',dict(passed=True,training_runs=2*len(a.seeds),seeds=a.seeds,
            common_test_seed=98000000,validation_only_selection=True,source_sha256=source_hashes(),original_models_unchanged=True))
        save('complete')
    except BaseException as exc:save('failed',repr(exc));raise
    finally:lock.seek(0);msvcrt.locking(lock.fileno(),msvcrt.LK_UNLCK,1);lock.close()


if __name__=='__main__':main()