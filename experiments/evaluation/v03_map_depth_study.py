"""Compare MAP Minimax depths on repaired v0.3 with common swapped deals."""
from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path
import random
import time

from experiments.evaluation.matched_runner import atomic_json, run_matched
from experiments.evaluation.v03_map_decision_study import make_agent
from sgs2v2.agents.search.agent import MAPMinimaxAgent
from sgs2v2.engine import Game

OPPONENTS = ('fixed', 'map_heuristic', 'map_fixed_h64')
EVALUATOR = 'material_judgment'


def group_name(depth, opponent):
    return f'map_minimax_d{depth}_vs_{opponent}'


def play(job):
    depth, opponent, seed, team = (job[k] for k in ('depth','opponent','seed','team'))
    game = Game(seed, ruleset='v0.3')
    players = {}
    for seat, player in enumerate(game.players):
        policy_seed = seed * 1009 + seat * 7919
        players[seat] = (MAPMinimaxAgent(depth=depth, seed=policy_seed, evaluator=EVALUATOR)
                         if player['team'] == team else make_agent(opponent, policy_seed))
    wall = cpu = 0.0
    decisions = nodes = 0
    for _ in range(10000):
        if game.terminal:
            break
        seat = game.current
        obs = game.observe(seat)
        own = game.players[seat]['team'] == team
        if own:
            t0, c0 = time.perf_counter(), time.process_time()
        action = players[seat].choose_action(obs)
        if own and len(obs['legal_actions']) > 1:
            wall += time.perf_counter() - t0
            cpu += time.process_time() - c0
            decisions += 1
            nodes += players[seat].last_stats.edges
        if action not in obs['legal_actions']:
            raise ValueError(f'Illegal move in {job}: {action}')
        game.step(action, return_obs=False)
    if not game.terminal or game.card_conservation() != Counter(game.card_counts):
        raise RuntimeError(f'Termination or conservation check failed: {job}')
    result = 'draw' if game.winner is None else 'win' if game.winner == team else 'loss'
    return dict(seed=seed, candidate_team=team, group=group_name(depth,opponent), result=result,
                score={'win':1., 'draw':.5, 'loss':0.}[result], turns=game.turn_count,
                candidate_seconds=wall, candidate_cpu_seconds=cpu, candidate_decisions=decisions,
                candidate_search_edges=nodes)


def paired_difference(a, b):
    def blocks(rows):
        pairs = {}
        for row in rows:
            sides = pairs.setdefault(row['seed'], {})
            side = row['candidate_team']
            if side not in (0,1) or side in sides:
                raise ValueError('Invalid or duplicate side')
            sides[side] = row['result'] == 'win'
        if any(set(sides) != {0,1} for sides in pairs.values()):
            raise ValueError('Incomplete swap pair')
        return {seed: sum(sides.values())/2 for seed,sides in pairs.items()}
    a,b = blocks(a),blocks(b)
    if not a or a.keys() != b.keys():
        raise ValueError('Comparison requires identical deal seeds')
    diff = [b[seed]-a[seed] for seed in sorted(a)]
    rng = random.Random(38492)
    draws = sorted(sum(rng.choices(diff,k=len(diff)))/len(diff) for _ in range(4000)) if len(diff)>1 else None
    return dict(pairs=len(diff), difference_pp=100*sum(diff)/len(diff),
                paired_95_ci_pp=[100*draws[100],100*draws[3899]] if draws else None)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--pairs',type=int,required=True)
    p.add_argument('--seed',type=int,required=True)
    p.add_argument('--depths',type=int,nargs='+',default=[2,5])
    p.add_argument('--opponents',nargs='+',choices=OPPONENTS,default=list(OPPONENTS[:2]))
    p.add_argument('--workers',type=int,default=4)
    p.add_argument('--resume',action='store_true')
    a = p.parse_args()
    depths = sorted(set(a.depths))
    if min(a.pairs,a.workers,depths[0])<1 or a.seed<0 or len(depths)!=len(a.depths) or len(set(a.opponents))!=len(a.opponents):
        p.error('Positive counts, distinct depths and opponents, and a nonnegative seed are required')
    config = dict(ruleset='v0.3', evaluator=EVALUATOR, depths=depths, opponents=a.opponents,
                  seed=a.seed, pairs=a.pairs, matching='same deal, both assignments per matchup',
                  inference='one joint MAP hand-kind allocation from visible information')
    jobs = [dict(depth=d,opponent=o,seed=s,team=t) for d in depths for o in a.opponents
            for s in range(a.seed,a.seed+a.pairs) for t in (0,1)]
    rows = run_matched(a.out,config,jobs,play,workers=a.workers,resume=a.resume)
    groups = {group_name(d,o):[] for d in depths for o in a.opponents}
    for row in rows:
        groups[row['group']].append(row)
    costs = {}
    for g,items in groups.items():
        decisions = sum(r['candidate_decisions'] for r in items)
        costs[g] = dict(cpu_ms_per_choice=1000*sum(r['candidate_cpu_seconds'] for r in items)/max(1,decisions),
                        cpu_seconds=sum(r['candidate_cpu_seconds'] for r in items),
                        edges_per_choice=sum(r['candidate_search_edges'] for r in items)/max(1,decisions))
    differences = [dict(depth=d, reference_depth=depths[0], opponent=o,
                        **paired_difference(groups[group_name(depths[0],o)],groups[group_name(d,o)]))
                   for d in depths[1:] for o in a.opponents]
    atomic_json(a.out/'depth_results.json',dict(config=config, complete=True, costs=costs, comparisons=differences))


if __name__ == '__main__':
    main()
