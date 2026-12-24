"""Equal-work ISMCTS versus flat Monte Carlo, paired across three opponents.

This evaluates an explicitly budgeted flat variant, not the historical unlimited
random-to-terminal baseline. No parameters are selected on this test set.
"""
from __future__ import annotations
import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import time

from sgs2v2.engine import Game
from sgs2v2.agents.mcts.agent import InformationSetMCTSAgent
from sgs2v2.agents.rollout.budgeted import BudgetedFlatRolloutAgent
from experiments.evaluation.agent_tournament import make_agent, seat_seed
from experiments.evaluation import matched_runner
from experiments.maintenance.resume_frozen_mappo import retry_writer

METHODS = ('flat', 'ismcts')
OPPONENTS = ('rule', 'minimax', 'mappo')
RIVALS = {'rule':'belief_fixed', 'minimax':'search_d2', 'mappo':'mappo_global'}
TRAINING_SEEDS = (11,22,33)
_atomic_json = retry_writer(matched_runner.atomic_json)


def make_jobs(pairs, seed_start, budgets, opponents, models, horizon=128):
    return [{'method':method,'budget':budget,'opponent':opponent,'seed':seed_start+index,
             'candidate_team':team,'horizon':horizon,'models':str(Path(models).resolve()),
             'opponent_training_seed':TRAINING_SEEDS[index%3] if opponent=='mappo' else None}
            for method in METHODS for budget in budgets for opponent in opponents
            for index in range(pairs) for team in (0,1)]


def play(job):
    import torch
    torch.set_num_threads(1)
    game=Game(job['seed'])
    agents={}
    for seat,player in enumerate(game.players):
        if player['team']==job['candidate_team']:
            cls=InformationSetMCTSAgent if job['method']=='ismcts' else BudgetedFlatRolloutAgent
            agents[seat]=cls(budget=job['budget'],horizon=job['horizon'],
                            seed=seat_seed(job['seed'],'mc_budget_shared',seat))
        else:
            name=RIVALS[job['opponent']]
            agents[seat]=make_agent(name,seat_seed(job['seed'],name,seat),Path(job['models']),
                                    job['opponent_training_seed'])
    counts=Counter();candidate_seconds=opponent_seconds=0.
    candidate_decisions=opponent_decisions=decisions=0
    maximum_seconds=0.;maximum_depth=0;trace=[];tick=time.perf_counter()
    while not game.terminal:
        seat=game.current;obs=game.observe(seat);policy=agents[seat]
        start=time.perf_counter();action=policy.choose_action(obs);seconds=time.perf_counter()-start
        if game.players[seat]['team']==job['candidate_team']:
            candidate_seconds+=seconds;candidate_decisions+=1;maximum_seconds=max(maximum_seconds,seconds)
            stat=policy.last_stats
            for name in ('engine_steps','simulations','terminal_simulations','truncated_simulations',
                         'horizon_truncations','budget_truncations','tree_nodes','tree_edges',
                         'tree_selection_steps','root_actions','visited_root_actions'):
                counts[name]+=getattr(stat,name)
            maximum_depth=max(maximum_depth,stat.maximum_tree_depth)
            if len(obs['legal_actions'])>1:
                counts['choice_decisions']+=1
                counts['choice_root_actions']+=len(obs['legal_actions'])
                if stat.engine_steps!=job['budget']:raise RuntimeError('Unequal simulation-step budget')
            else:
                counts['forced_decisions']+=1
                if stat.engine_steps:raise RuntimeError('Forced action consumed search budget')
            if len(trace)<4:
                trace.append({'seat':seat,'phase':obs['phase'],'legal_actions':len(obs['legal_actions']),
                              'action':action,'stats':policy.diagnostics()['stats']})
        else:
            opponent_seconds+=seconds;opponent_decisions+=1
        if action not in obs['legal_actions']:raise RuntimeError('Illegal real-game action')
        game.step(action);decisions+=1
        if decisions>10000:raise RuntimeError('Decision safety cap, not a terminal draw')
    result='draw' if game.winner is None else 'win' if game.winner==job['candidate_team'] else 'loss'
    return {'group':f'{job["method"]}/{job["budget"]} vs {job["opponent"]}',
            'seed':job['seed'],'candidate_team':job['candidate_team'],'result':result,
            'score':{'win':1.,'draw':.5,'loss':0.}[result],
            'candidate_seconds':candidate_seconds,'candidate_decisions':candidate_decisions,
            'opponent_seconds':opponent_seconds,'opponent_decisions':opponent_decisions,
            'elapsed_seconds':time.perf_counter()-tick,'turns':game.turn_count,'decisions':decisions,
            'simulation_counts':dict(counts),'candidate_max_seconds':maximum_seconds,
            'maximum_tree_depth':maximum_depth,'first_decisions':trace,
            'opponent_training_seed':job['opponent_training_seed']}


def paired_difference(a,b,bootstrap_samples=3000):
    import numpy as np
    maps=[]
    for rows in (a,b):
        grouped=defaultdict(dict)
        for row in rows:
            if row['candidate_team'] in grouped[row['seed']]:raise ValueError('Duplicate seed/team')
            grouped[row['seed']][row['candidate_team']]=float(row['result']=='win')
        maps.append({seed:(values[0]+values[1])/2 for seed,values in grouped.items() if set(values)=={0,1}})
    common=sorted(maps[0].keys()&maps[1].keys())
    if not common:return None
    difference=np.array([maps[0][seed]-maps[1][seed] for seed in common])
    rng=np.random.default_rng(193871)
    estimates=difference[rng.integers(len(common),size=(bootstrap_samples,len(common)))].mean(axis=1)
    return {'complete_seed_pairs':len(common),'win_rate_difference':float(difference.mean()),
            'paired_ci95':[float(x) for x in np.quantile(estimates,[.025,.975])],
            'direction':'ISMCTS minus flat; identical game seeds, team assignments and opponent models'}


def load_groups(out):
    groups=defaultdict(list)
    for p in (out/'games').glob('*.json'):
        row=json.loads(p.read_text());groups[row['group']].append(row)
    return groups


def write_figures(out, summary, args):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'pdf.fonttype':42})
    colors={'flat':'#d27424','ismcts':'#1d65a6'}
    fig,axes=plt.subplots(2,len(args.opponents),figsize=(4.1*len(args.opponents),6),squeeze=False)
    for index,opponent in enumerate(args.opponents):
        for method in METHODS:
            points=[]
            for budget in sorted(args.budgets):
                r=summary['summaries'].get(f'{method}/{budget} vs {opponent}')
                if r:points.append((budget,r))
            if not points:continue
            x=[b for b,r in points];y=[r['win_rate']*100 for b,r in points]
            axes[0,index].plot(x,y,'o-',color=colors[method],label='ISMCTS' if method=='ismcts' else 'Flat MC')
            if all(r.get('paired_win_95_ci') for b,r in points):
                axes[0,index].fill_between(x,[r['paired_win_95_ci'][0]*100 for b,r in points],
                          [r['paired_win_95_ci'][1]*100 for b,r in points],color=colors[method],alpha=.13)
            axes[1,index].plot(x,[r['seconds_per_candidate_decision']*1000 for b,r in points],
                              'o-',color=colors[method])
        axes[0,index].set_title({'rule':'vs Fixed rule','minimax':'vs Minimax d=2','mappo':'vs MAPPO'}[opponent])
        axes[0,index].set_ylim(0,100)
        axes[1,index].set_ylabel('Decision time (ms)')
        axes[1,index].set_xlabel('Simulated decision budget')
        axes[0,index].set_ylabel('Win rate (%)')
        for row in (0,1):
            axes[row,index].set_xscale('log',base=2)
            axes[row,index].set_xticks(sorted(args.budgets),[str(b) for b in sorted(args.budgets)])
            axes[row,index].grid(alpha=.2)
            axes[row,index].spines[['top','right']].set_visible(False)
    if axes[0,0].lines:axes[0,0].legend(frameon=False)
    fig.tight_layout()
    for ext in ('png','pdf'):fig.savefig(out/f'budget_comparison.{ext}',dpi=240)
    plt.close(fig)


def write_report(out,summary,args,plot=False):
    complete=summary['status']=='complete'
    diagnostics={};differences={}
    if complete or plot:
        groups=load_groups(out)
        for key,rows in groups.items():
            total=Counter()
            for row in rows:total.update(row['simulation_counts'])
            diagnostics[key]={'counts':dict(total),
                 'terminal_fraction':total['terminal_simulations']/max(1,total['simulations']),
                 'choice_root_coverage':total['visited_root_actions']/max(1,total['choice_root_actions']),
                 'max_tree_depth':max(r['maximum_tree_depth'] for r in rows),
                 'mean_game_seconds':sum(r['elapsed_seconds'] for r in rows)/len(rows)}
        for opponent in args.opponents:
            for budget in args.budgets:
                contrast=paired_difference(groups[f'ismcts/{budget} vs {opponent}'],
                                           groups[f'flat/{budget} vs {opponent}'])
                if contrast:differences[f'{budget} vs {opponent}']=contrast
        _atomic_json(out/'simulation_diagnostics.json',diagnostics)
        _atomic_json(out/'paired_differences.json',differences)
    lines=['# Equal-work Monte Carlo comparison','',f'Status: {summary["status"]}',
           f'Games: {summary["completed_games"]}/{summary["target_games"]}',
           f'Phase: {args.phase}; paired seeds per configuration: {args.pairs}', '',
           'Flat MC and single-observer ISMCTS have the same posterior, work cap, horizon, fixed leaf score and random rollout policy.',
           'This budgeted flat variant is NOT the historical full-game rollout4 baseline.',
           'Both consume the exact simulated decision budget on every choice; forced actions consume zero.',
           'A nonterminal cutoff is a positional estimate, not a real-game draw. No time-based early stopping.',
           'Only completed paired groups yield final intervals. Fixed three-model population; no general convergence claim.', '',
           '| Candidate | Games | Wins | Draws | Win rate | Paired 95% interval | ms/decision |',
           '|---|---:|---:|---:|---:|---:|---:|']
    for key,r in sorted(summary['summaries'].items()):
        ci=r.get('paired_win_95_ci');interval=f'{ci[0]:.1%} to {ci[1]:.1%}' if ci else 'pending'
        lines.append(f'| {key} | {r["games"]} | {r["wins"]} | {r["draws"]} | {r["win_rate"]:.1%} | '
                     f'{interval} | {r["seconds_per_candidate_decision"]*1000:.2f} |')
    if differences:
        lines+=['','| Budget / Opponent | Paired difference (ISMCTS - flat) | 95% interval |',
                   '|---|---:|---:|']
        for key,r in sorted(differences.items()):
            lo,hi=r['paired_ci95']
            lines.append(f'| {key} | {r["win_rate_difference"]:+.1%} | {lo:+.1%} to {hi:+.1%} |')
    lines+=['','Tree variant: root-observer history, observable-outcome branches, legal-action availability UCT; '
               'opponents minimize root-team utility inside sampled trees. Not an equilibrium solver.',
               'Bootstrap degeneracy at all-win/all-loss is empirical, not certainty. '
               'Interim results may be biased by unfinished slow games.',
               'Source/model hashes: config.json. Each game records budget usage and a few initial decision traces.']
    (out/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    if plot and summary['summaries']:write_figures(out,summary,args)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--models',type=Path,required=True)
    parser.add_argument('--pairs',type=int,default=270)
    parser.add_argument('--seed',type=int,default=105700000)
    parser.add_argument('--budgets',type=int,nargs='+',default=[1024,4096,16384])
    parser.add_argument('--horizon',type=int,default=128)
    parser.add_argument('--opponents',nargs='+',choices=OPPONENTS,default=list(OPPONENTS))
    parser.add_argument('--workers',type=int,default=6)
    parser.add_argument('--phase',choices=('pilot','main','smoke'),default='main')
    parser.add_argument('--resume',action='store_true')
    args=parser.parse_args()
    if min(args.pairs,args.horizon,args.workers,*args.budgets)<=0 or args.pairs%3:
        parser.error('Positive counts; paired seeds divisible by three')
    if len(set(args.budgets))!=len(args.budgets) or len(set(args.opponents))!=len(args.opponents):
        parser.error('No duplicate budgets or opponents')
    args.out=args.out.resolve();args.models=args.models.resolve()
    model_hashes={}
    if 'mappo' in args.opponents:
        for seed in TRAINING_SEEDS:
            p=args.models/f'centralized_seed{seed}.pt';model_hashes[p.name]=hashlib.sha256(p.read_bytes()).hexdigest()
    config={'phase':args.phase,'pairs':args.pairs,'seed':args.seed,'budgets':args.budgets,'horizon':args.horizon,
            'methods':list(METHODS),'opponents':args.opponents,'model_sha256':model_hashes,
            'opponent_model_schedule':'11,22,33 cyclic; same opponent for both candidate methods and swapped teams',
            'work_unit':'one simulated explicit engine decision; exact budget per nonforced real decision',
            'leaf':'0.5 + 0.5 * frozen material evaluate_state; terminal win/draw/loss=1/0.5/0',
            'rollout':'uniform random legal moves for all seats outside tree',
            'flat_allocation':'round robin root actions in a per-decision seeded shuffled order',
            'tree_selection':'availability UCT c=sqrt(2), own team maximize and enemy minimize; most-visited root action',
            'approximation':'single-root-observer action/observation history with outcome branches; no non-root private trees',
            'workers':args.workers,'torch_threads_per_worker':1}
    last=[0.]
    def reporting_write(path,data):
        _atomic_json(path,data)
        if Path(path).name=='summary.json':
            now=time.perf_counter();plot=data['status']=='complete' or now-last[0]>180
            write_report(args.out,data,args,plot)
            if plot:last[0]=now
    matched_runner.atomic_json=reporting_write
    jobs=make_jobs(args.pairs,args.seed,args.budgets,args.opponents,args.models,args.horizon)
    matched_runner.run_matched(args.out,config,jobs,play,args.workers,args.resume)


if __name__=='__main__':main()
