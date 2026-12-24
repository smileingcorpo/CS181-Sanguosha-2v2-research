"""Equal soft-wall-time evaluator comparison, separate from fixed-depth experiments."""
import argparse
from collections import Counter
from pathlib import Path
import time
from sgs2v2.engine import Game
from sgs2v2.agents.search.budgeted import BudgetedBeliefSearchAgent
from experiments.evaluation.probability_robustness import opponent_agent
from experiments.evaluation.matched_runner import run_matched,atomic_json


def play(job):
    game=Game(job['seed'])
    candidate=BudgetedBeliefSearchAgent(seconds=job['seconds'],max_depth=job['max_depth'],samples=job['samples'],
                seed=job['seed']*1009,evaluator=job['evaluator'])
    rival=opponent_agent(job['opponent']);counts=Counter();seconds=0.;depths=Counter();delays=[];decisions=0
    while not game.terminal:
        obs=game.observe(game.current)
        if game.players[game.current]['team']==job['candidate_team']:
            tick=time.perf_counter();action=candidate.choose_action(obs);elapsed=time.perf_counter()-tick
            seconds+=elapsed;delays.append(elapsed)
            diag=candidate.diagnostics();counts['candidate_decisions']+=1
            if len(obs['legal_actions'])>1:
                counts['choice_decisions']+=1;depths[diag['completed_depth']]+=1
                counts['fallbacks']+=int(diag['used_fallback']);counts['budget_stops']+=int(diag['budget_exceeded'])
            counts['nodes']+=diag['stats']['nodes'];counts['cutoffs']+=diag['stats']['cutoffs']
        else:action=rival.choose_action(obs) if rival else game.policy_rng.choice(obs['legal_actions'])
        game.step(action);decisions+=1
        if decisions>10000:raise RuntimeError('Decision safety cap')
    outcome='draw' if game.winner is None else 'win' if game.winner==job['candidate_team'] else 'loss'
    delays.sort()
    return {'group':f"{job['evaluator']}/{job['seconds']:g}s vs {job['opponent']}",'seed':job['seed'],
            'candidate_team':job['candidate_team'],'result':outcome,'score':{'win':1.,'draw':.5,'loss':0.}[outcome],
            'candidate_seconds':seconds,'candidate_decisions':counts['candidate_decisions'],'turns':game.turn_count,
            'search_counts':dict(counts),'completed_depths':dict(depths),
            'decision_p95_seconds':delays[min(len(delays)-1,int(.95*len(delays)))] if delays else 0.,
            'decision_max_seconds':max(delays,default=0.)}


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--pairs',type=int,default=50);p.add_argument('--seed',type=int,default=99000000)
    p.add_argument('--workers',type=int,default=2);p.add_argument('--budgets',type=float,nargs='+',default=[.03,.1,.3])
    p.add_argument('--max-depth',type=int,default=5);p.add_argument('--samples',type=int,default=4)
    p.add_argument('--resume',action='store_true');a=p.parse_args()
    import math
    if min(a.pairs,a.workers,a.max_depth,a.samples)<=0 or any(not math.isfinite(x) or x<=0 for x in a.budgets):p.error('Invalid experiment budget')
    if len(set(a.budgets))!=len(a.budgets):p.error('Duplicate budgets')
    config={'pairs':a.pairs,'seed':a.seed,'budgets':a.budgets,'max_depth':a.max_depth,'samples':a.samples,
            'evaluators':['hp_only','material','tactical'],'opponents':['balanced','aggressive'],
            'limit':'soft wall time, same hardware/concurrency; all iterations use all sampled worlds and root actions',
            'fallback':'unchanged history_plus_state fixed heuristic if no full iteration finishes'}
    jobs=[{'seconds':seconds,'evaluator':ev,'opponent':opponent,'max_depth':a.max_depth,'samples':a.samples,
           'seed':a.seed+i,'candidate_team':team}
          for seconds in a.budgets for ev in config['evaluators'] for opponent in config['opponents'] for i in range(a.pairs) for team in (0,1)]
    rows=run_matched(a.out,config,jobs,play,a.workers,a.resume)
    groups={}
    for row in rows:
        g=groups.setdefault(row['group'],{'counts':Counter(),'depths':Counter(),'max_seconds':0.})
        g['counts'].update(row['search_counts']);g['depths'].update(row['completed_depths'])
        g['max_seconds']=max(g['max_seconds'],row['decision_max_seconds'])
    for g in groups.values():
        g['counts']=dict(g['counts']);g['depths']=dict(g['depths'])
        g['fallback_rate']=g['counts'].get('fallbacks',0)/max(1,g['counts'].get('choice_decisions',0))
    atomic_json(a.out/'search_diagnostics.json',groups)
    from experiments.visualization.plot_research import plot_research
    plot_research(a.out,'search')


if __name__=='__main__':main()
