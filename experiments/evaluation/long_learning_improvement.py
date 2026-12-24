"""Frozen-checkpoint common-seed tests of old, longer, imitation and MAPPO actors."""
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path
import time
import torch

from experiments.evaluation.expanded_baselines import atomic_json
from experiments.evaluation.probability_fixed_diagnosis import observation,check_game,outcome
from experiments.evaluation.structural_probability_study import make_agent
from experiments.evaluation.v03_multiseed_benchmark import summarize_clustered
from sgs2v2.agents.mappo.agent import MAPPOAgent
from sgs2v2.engine import Game

_CACHE={}


def play(job):
    name,checkpoint,opponent,seed,samples=job
    torch.set_num_threads(1)
    if checkpoint not in _CACHE:_CACHE[checkpoint]=MAPPOAgent(checkpoint)
    actor=_CACHE[checkpoint];rows=[]
    for team in (0,1):
        env=Game(seed,ruleset='v0.3')
        rivals={p['seat']:make_agent(opponent,seed*1009+p['seat']*7919,samples) for p in env.players if p['team']!=team}
        start=time.perf_counter()
        for i in range(10000):
            if env.terminal:break
            obs=observation(env)
            action=actor.choose_action(obs) if env.players[env.current]['team']==team else rivals[env.current].choose_action(obs)
            if action not in obs['legal_actions']:raise AssertionError('Illegal action')
            env.step(action)
        if not env.terminal:raise RuntimeError('Game safety cap')
        check_game(env);score=outcome(env,team)
        rows.append(dict(seed=seed,candidate_team=team,score=score,result={0.:'loss',.5:'draw',1.:'win'}[score],
                         turns=env.turn_count,elapsed_seconds=time.perf_counter()-start))
    return dict(group=name,seed=seed,rows=rows)


def run(root,seeds,pairs,workers,source_hashes,seed_offset=0):
    out=root/'benchmark';out.mkdir(exist_ok=True)
    opponent=json.loads((root/'probability/selected_agent.json').read_text())['params']
    models={}
    for seed in seeds:
        models['old',seed]=root/f'baseline/seed{seed}.pt'
        models['long',seed]=root/f'training/long_seed{seed}/actor_best_validation.pt'
        models['warm',seed]=root/f'training/warm_seed{seed}/actor_best_validation.pt'
        models['imitation',seed]=root/f'imitation/seed{seed}/actor_best.pt'
    hashes={str(p.relative_to(root)):hashlib.sha256(p.read_bytes()).hexdigest() for p in models.values()}
    identity=dict(models=hashes,opponent=opponent,seed_start=104000000+seed_offset,pairs=pairs,training_seeds=seeds,samples=32,sources=source_hashes)
    manifest=out/'manifest.json'
    if manifest.exists() and json.loads(manifest.read_text())!=identity:raise ValueError('Benchmark identity changed')
    atomic_json(manifest,identity)
    reports=[]
    for method in ('old','long','imitation','warm'):
        for rival,params in (('fixed',None),('probability',opponent)):
            group=f'{method}_vs_{rival}';by_seed={}
            for train_seed in seeds:
                records=[];jobs=[]
                for i in range(pairs):
                    seed=104000000+seed_offset+i;path=out/group/f'seed{train_seed}'/f'{seed}.json'
                    if path.exists():
                        r=json.loads(path.read_text())
                        if r['group']!=group or r['seed']!=seed or [x['candidate_team'] for x in r['rows']]!=[0,1]:raise ValueError('Benchmark pair identity changed')
                        records.append(r)
                    else:jobs.append((group,str(models[method,train_seed]),params,seed,32))
                with ProcessPoolExecutor(max_workers=workers) as pool:
                    for r in pool.map(play,jobs,chunksize=1):
                        atomic_json(out/group/f'seed{train_seed}'/f"{r['seed']}.json",r);records.append(r)
                        atomic_json(out/'status.json',dict(status='running',group=group,training_seed=train_seed,pairs=len(records),target_pairs=pairs))
                by_seed[train_seed]=sorted(records,key=lambda r:r['seed'])
            summary=summarize_clustered(by_seed,reps=6000);summary['group']=group;reports.append(summary)
            atomic_json(out/'summary.json',dict(complete=False,groups=reports))
    atomic_json(out/'summary.json',dict(complete=True,groups=reports))
    atomic_json(out/'status.json',dict(status='complete'))
    lines=['# Independent learning comparison','','| Method vs opponent | Games | Win rate | Crossed 95% CI |','|---|---:|---:|---:|']
    for r in reports:
        lo,hi=r['crossed_bootstrap_95_ci']
        lines.append(f"| {r['group']} | {r['pooled_games']} | {r['pooled_win_rate']:.2%} | {lo:.2%} to {hi:.2%} |")
    lines+=['','All configured training seeds included. No test checkpoint selection.',
            'Imitation/extra training have additional compute cost. No guarantee of 75% win rate.']
    (out/'RESULTS.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(9,4))
    for i,r in enumerate(reports):
        y=r['pooled_win_rate'];lo,hi=r['crossed_bootstrap_95_ci']
        ax.errorbar(i,y,yerr=[[max(0,y-lo)],[max(0,hi-y)]],fmt='o',capsize=4)
    ax.set_xticks(range(len(reports)),[r['group'].replace('_vs_','\nvs ') for r in reports],fontsize=8)
    ax.axhline(.5,color='gray',ls='--');ax.set(ylabel='Win rate',ylim=(0,1));ax.grid(axis='y',alpha=.2);fig.tight_layout()
    for ext in ('png','pdf'):fig.savefig(out/f'win_rates.{ext}',dpi=200)
    plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,4))
    for variant in ('long','warm'):
        curves=[]
        for seed in seeds:
            path=root/f'training/{variant}_seed{seed}/evaluations.jsonl'
            values=[json.loads(line) for line in path.read_text().splitlines() if line.strip()]
            curves.append(values)
            ax.plot([v['steps'] for v in values],[v['win_rate'] for v in values],alpha=.35,lw=1,label=f'{variant} seed {seed}')
        common=sorted(set.intersection(*({v['steps'] for v in curve} for curve in curves)))
        if common:
            ax.plot(common,[sum(next(v['win_rate'] for v in curve if v['steps']==step) for curve in curves)/len(curves) for step in common],lw=2,label=variant+' mean')
    ax.axhline(.5,color='gray',ls='--');ax.set(xlabel='Team decision nodes',ylabel='Validation win rate',ylim=(0,1))
    ax.legend(fontsize=7,ncol=2);ax.grid(alpha=.2);fig.tight_layout()
    for ext in ('png','pdf'):fig.savefig(out/f'learning_curves.{ext}',dpi=200)
    plt.close(fig)
