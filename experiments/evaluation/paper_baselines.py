"""Frozen final-policy comparison for the paper-inspired baseline study.

Training seeds are all retained, not ranked/selected. Paired bootstrap clusters
by deal seed and retains swapped seats and fixed trained-model combinations.
Intervals condition on the three trained seeds; they are not algorithm-wide CIs.
"""
from __future__ import annotations
import argparse
from collections import defaultdict
from functools import lru_cache
import json
from pathlib import Path
import time
import numpy as np
from sgs2v2.engine import Game
from sgs2v2.agents.paper_vdma.agent import PaperVDMAAgent
from experiments.evaluation.agent_tournament import make_agent, seat_seed, TRAINING_SEEDS, MODEL_POLICIES
from experiments.evaluation import matched_runner
from experiments.maintenance.resume_frozen_mappo import retry_writer

MODES = ('vdma_core','recurrent_ac')
OPPONENTS = ('belief_fixed','search_d2','rollout4','mappo_global','ppo_local')
_atomic_json = retry_writer(matched_runner.atomic_json)


def make_jobs(root, pairs=108, head_pairs=324, seed=106900000, training_seeds=TRAINING_SEEDS, opponents=OPPONENTS):
    root = str(Path(root).resolve())
    jobs = []
    for mode in MODES:
        for training_seed in training_seeds:
            for opponent in opponents:
                for index in range(pairs):
                    for team in (0,1):
                        jobs.append({'a':mode,'b':opponent,'a_training_seed':training_seed,
                            'b_training_seed':TRAINING_SEEDS[index%3] if opponent in MODEL_POLICIES else None,
                            'seed':seed+index,'candidate_team':team,'root':root})
    size = len(training_seeds)
    for index in range(head_pairs):
        for team in (0,1):
            jobs.append({'a':'vdma_core','b':'recurrent_ac','a_training_seed':training_seeds[index%size],
                'b_training_seed':training_seeds[(index//size)%size],
                'seed':seed+100000+index,'candidate_team':team,'root':root})
    return jobs


@lru_cache(maxsize=12)
def paper_actor(checkpoint):
    return PaperVDMAAgent(checkpoint).actor


def policy(name, training_seed, job, seat):
    root = Path(job['root'])
    if name in MODES:
        # Cache stateless weights only, NEVER per-seat recurrent memory.
        return PaperVDMAAgent(actor=paper_actor(str(root/'training'/f'{name}_seed{training_seed}'/'actor_latest.pt')))
    return make_agent(name,seat_seed(job['seed'],name,seat),root/'models',training_seed)


def play(job):
    import torch
    torch.set_num_threads(1)
    game = Game(job['seed'])
    agents = {}
    for s,p in enumerate(game.players):
        side = 'a' if p['team'] == job['candidate_team'] else 'b'
        agents[s] = policy(job[side],job[side+'_training_seed'],job,s)
    seconds = {'a':0.,'b':0.}; decisions = {'a':0,'b':0}; total = 0
    start = time.perf_counter()
    while not game.terminal:
        seat = game.current
        side = 'a' if game.players[seat]['team'] == job['candidate_team'] else 'b'
        obs = game.observe(seat)
        tick = time.perf_counter(); action = agents[seat].choose_action(obs)
        seconds[side] += time.perf_counter()-tick; decisions[side] += 1
        if action not in obs['legal_actions']: raise RuntimeError('Illegal action')
        game.step(action); total += 1
        if total > 10000: raise RuntimeError('Safety cap exceeded, not a draw')
    outcome = 'draw' if game.winner is None else 'win' if game.winner == job['candidate_team'] else 'loss'
    return {'group':f"{job['a']}/seed{job['a_training_seed']} vs {job['b']}/seed{job['b_training_seed']}",
        'seed':job['seed'],'candidate_team':job['candidate_team'],'result':outcome,
        'score':{'win':1.,'draw':.5,'loss':0.}[outcome], 'candidate_seconds':seconds['a'],
        'opponent_seconds':seconds['b'],'candidate_decisions':decisions['a'],'opponent_decisions':decisions['b'],
        'elapsed_seconds':time.perf_counter()-start,'turns':game.turn_count,'decisions':total,
        'mode':job['a'],'opponent':job['b'],'training_seed':job['a_training_seed'],
        'opponent_training_seed':job['b_training_seed']}


def paired_differences(rows, expected_per_seed=6):
    grouped = defaultdict(dict)
    for row in rows:
        if row['opponent'] not in OPPONENTS: continue
        key = (row['seed'],row['training_seed'],row['candidate_team'],row['opponent_training_seed'])
        bucket = grouped[(row['opponent'],row['mode'])]
        if key in bucket: raise ValueError('Duplicate paired outcome')
        bucket[key] = row
    result = {}
    for opponent in OPPONENTS:
        a = grouped[(opponent,'vdma_core')]; b = grouped[(opponent,'recurrent_ac')]
        clusters = defaultdict(list)
        for key in a.keys() & b.keys():
            clusters[key[0]].append(float(a[key]['result']=='win')-float(b[key]['result']=='win'))
        values = [sum(v)/len(v) for v in clusters.values() if len(v)==expected_per_seed]
        record = {'complete_deal_clusters':len(values),'win_rate_difference':None,'paired_95_ci':None}
        if values:
            record['win_rate_difference'] = float(np.mean(values))
        if len(values) >= 2:
            rng = np.random.default_rng(712919)
            boot = rng.choice(values,size=(3000,len(values))).mean(1)
            record['paired_95_ci'] = np.quantile(boot,[.025,.975]).tolist()
        result[opponent] = record
    return result


def figures(root, rows):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    root = Path(root)
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'pdf.fonttype':42})
    fig,axes = plt.subplots(1,2,figsize=(10,3.6))
    labels = {'vdma_core':'VDMA core (adapted)','recurrent_ac':'Recurrent AC control'}
    for mode in MODES:
        trajectories = []
        for seed in TRAINING_SEEDS:
            file = root/'training'/f'{mode}_seed{seed}'/'evaluations.jsonl'
            if file.exists(): trajectories.append([json.loads(l) for l in file.read_text(encoding='utf-8').splitlines() if l])
        common = sorted(set.intersection(*[{r['steps'] for r in rs} for rs in trajectories])) if trajectories else []
        if common:
            matrix = np.asarray([[next(r['win_rate'] for r in rs if r['steps']==step) for step in common] for rs in trajectories])
            line, = axes[0].plot(np.asarray(common)/1e6,matrix.mean(0),label=labels[mode])
            axes[0].fill_between(np.asarray(common)/1e6,matrix.min(0),matrix.max(0),alpha=.15,color=line.get_color())
        rates = []
        for opponent in OPPONENTS:
            selected = [r for r in rows if r['mode']==mode and r['opponent']==opponent]
            rates.append(sum(r['result']=='win' for r in selected)/len(selected) if selected else np.nan)
        axes[1].plot(range(len(OPPONENTS)),rates,'o-',label=labels[mode])
    axes[0].set(xlabel='Training decisions (million)',ylabel='Validation win rate',ylim=(0,1))
    axes[1].set(ylabel='Test win rate',ylim=(0,1),xticks=range(len(OPPONENTS)),
                xticklabels=['Belief','Minimax','Flat MC','MAPPO','PPO'])
    for ax in axes:
        ax.grid(alpha=.2)
        if ax.get_legend_handles_labels()[0]: ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(root/'paper_comparison.png',dpi=200); fig.savefig(root/'paper_comparison.pdf'); plt.close(fig)


def audit(root,jobs):
    expected = {matched_runner.job_id(j):j for j in jobs}; found = {}
    for path in (Path(root)/'evaluation'/'games').glob('*.json'):
        r = json.loads(path.read_text(encoding='utf-8')); key = r['job_id']
        if key not in expected or r['job'] != expected[key] or key in found:
            raise ValueError('Unexpected, duplicate or mismatched final game')
        if r['score'] != {'win':1.,'draw':.5,'loss':0.}[r['result']]: raise ValueError('Outcome mismatch')
        found[key] = r
    if set(found) != set(expected): raise ValueError('Missing final games')
    groups = defaultdict(list)
    for r in found.values(): groups[r['group']].append(r)
    if any(matched_runner.summarize(v)['complete_seed_pairs']*2 != len(v) for v in groups.values()):
        raise ValueError('Unpaired final evaluation')
    result = {'games':len(found),'groups':len(groups),'complete_seed_pairs':len(found)//2,
        'source_and_models_verified_separately_by_controller':True,
        'paired_differences':paired_differences(list(found.values()))}
    _atomic_json(Path(root)/'evaluation'/'audit.json',result)
    return list(found.values())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,required=True); p.add_argument('--pairs',type=int,default=108)
    p.add_argument('--head-pairs',type=int,default=324); p.add_argument('--workers',type=int,default=6)
    p.add_argument('--seed',type=int,default=106900000)
    p.add_argument('--training-seeds',type=int,nargs='+',default=list(TRAINING_SEEDS))
    p.add_argument('--opponents',nargs='+',choices=OPPONENTS,default=list(OPPONENTS))
    a = p.parse_args(); a.root = a.root.resolve()
    if min(a.pairs,a.head_pairs,a.workers) <= 0: p.error('Positive budgets required')
    jobs = make_jobs(a.root,a.pairs,a.head_pairs,a.seed,tuple(a.training_seeds),tuple(a.opponents))
    matched_runner.atomic_json = _atomic_json
    rows = matched_runner.run_matched(a.root/'evaluation',
        {'seed':a.seed,'pairs':a.pairs,'head_pairs':a.head_pairs,'training_seeds':a.training_seeds,
         'opponents':a.opponents,'selection':'final checkpoints only, all training seeds'},
        jobs,play,a.workers,resume=True)
    audit(a.root,jobs)
    _atomic_json(a.root/'evaluation'/'paired_differences.json',paired_differences(rows,2*len(a.training_seeds)))
    figures(a.root,rows)


if __name__ == '__main__': main()
