"""Paired v0.2 compatibility matches; separate small search smoke from win-rate cells."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import time
from sgs2v2.engine import Game
from sgs2v2.agents.probability.agent import HeuristicAgent
from sgs2v2.agents.search.agent import BeliefSearchAgent
from sgs2v2.agents.mcts.agent import InformationSetMCTSAgent
from sgs2v2.agents.rollout.budgeted import BudgetedFlatRolloutAgent


def make_agent(kind, seed, budget, horizon):
    if kind == 'random':return None
    if kind in ('deck_prior','state_only','history_plus_state'):
        return HeuristicAgent(inference_mode=kind)
    if kind == 'search':return BeliefSearchAgent(depth=1,samples=1,seed=seed)
    cls=InformationSetMCTSAgent if kind=='ismcts' else BudgetedFlatRolloutAgent
    return cls(budget=budget,horizon=horizon,seed=seed)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--pairs',type=int,default=50)
    p.add_argument('--search-pairs',type=int,default=2)
    p.add_argument('--seed',type=int,default=73000000)
    p.add_argument('--budget',type=int,default=128)
    p.add_argument('--horizon',type=int,default=16)
    a=p.parse_args()
    if min(a.pairs,a.search_pairs,a.budget,a.horizon)<=0:p.error('All budgets must be positive')
    a.out.mkdir(parents=True,exist_ok=False)
    configs=[('random','history_plus_state',a.pairs),('state_only','deck_prior',a.pairs),
             ('history_plus_state','deck_prior',a.pairs),('search','history_plus_state',a.search_pairs),
             ('flat','history_plus_state',a.search_pairs),('ismcts','history_plus_state',a.search_pairs)]
    results=[];tick=time.perf_counter()
    with (a.out/'games.jsonl').open('w',encoding='utf-8') as output:
        for group,(candidate,rival,pairs) in enumerate(configs):
            rows=[];uses=Counter();phases=Counter()
            for offset in range(pairs):
                for team in (0,1):
                    seed=a.seed+offset
                    g=Game(seed,ruleset='v0.2')
                    agents=[make_agent(candidate if t==team else rival,seed+t*1009,a.budget,a.horizon) for t in (0,1)]
                    steps=0;began=time.perf_counter()
                    while not g.terminal:
                        phases[g.phase]+=1
                        obs=g.observe(g.current)
                        agent=agents[g.players[g.current]['team']]
                        action=agent.choose_action(obs) if agent else g.policy_rng.choice(g.legal_actions())
                        if action['type'].startswith('use_'):uses[action['type'][4:]]+=1
                        g.step(action);steps+=1
                        if g.card_conservation()!=Counter(g.card_counts):raise AssertionError('Conservation failed')
                        if steps>10000:raise RuntimeError('Decision cap reached')
                    outcome='draw' if g.winner is None else 'win' if g.winner==team else 'loss'
                    row=dict(group=group,candidate=candidate,opponent=rival,seed=seed,candidate_team=team,
                             result=outcome,decisions=steps,turns=g.turn_count,seconds=time.perf_counter()-began,ruleset=g.ruleset)
                    rows.append(row);output.write(json.dumps(row)+'\n');output.flush()
            counts=Counter(r['result'] for r in rows)
            n=len(rows);rate=counts['win']/n;z=1.95996398454;den=1+z*z/n
            centre=(rate+z*z/(2*n))/den;radius=z*((rate*(1-rate)/n+z*z/(4*n*n))**.5)/den
            summary=dict(candidate=candidate,opponent=rival,games=n,wins=counts['win'],losses=counts['loss'],draws=counts['draw'],
                         win_rate=rate,descriptive_wilson95=[centre-radius,centre+radius],
                         purpose='compatibility_smoke' if pairs==a.search_pairs and candidate in ('search','flat','ismcts') else 'paired_functional_benchmark',
                         active_card_uses=dict(uses),decision_phases=dict(phases))
            results.append(summary)
            print(json.dumps(summary),flush=True)
    root=Path(__file__).resolve().parents[2]
    files=[*root.joinpath('sgs2v2').rglob('*.py'),Path(__file__)]
    report=dict(ruleset='v0.2',card_total=73,config={k:str(v) if isinstance(v,Path) else v for k,v in vars(a).items()},
                groups=results,seconds=time.perf_counter()-tick,
                limitations='Search groups are smoke tests, not strength estimates. Wilson intervals are marginal descriptive intervals; swapped games are paired and are not independent samples.',
                source_sha256={str(f.relative_to(root)).replace('\\','/'):hashlib.sha256(f.read_bytes()).hexdigest() for f in files})
    (a.out/'summary.json').write_text(json.dumps(report,indent=2),encoding='utf-8')


if __name__=='__main__':main()
