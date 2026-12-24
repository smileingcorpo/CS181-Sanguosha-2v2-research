"""Paired round robin across fixed inference, rollout, minimax and frozen PPO Actors.

Freeze this module and its dependencies before launching a long study. Model seeds
are balanced without choosing the best trained seed. Each seat owns a separate
policy instance; all policy adapters accept observations only.
"""
from __future__ import annotations
import argparse
from collections import Counter, defaultdict
from copy import deepcopy
from dataclasses import asdict
from functools import lru_cache
from itertools import combinations
import hashlib
import json
import math
from pathlib import Path
import random
import time

from sgs2v2.engine import Game
from sgs2v2.agents.probability.agent import AgentParams, HeuristicAgent, visible_unseen_counts
from sgs2v2.agents.rollout.agent import BeliefRolloutAgent
from sgs2v2.agents.search.agent import BeliefSearchAgent, complete_observation
from sgs2v2.inference.belief_sampling import sample_hidden_hands
from sgs2v2.inference.private_card_knowledge import known_cards_by_seat
from experiments.maintenance.resume_frozen_mappo import retry_writer
from experiments.evaluation import matched_runner

POLICIES = ('random', 'prior_fixed', 'belief_fixed', 'rollout4', 'search_d2', 'mappo_global', 'ppo_local')
LABELS = {'random':'Random', 'prior_fixed':'Prior + rule', 'belief_fixed':'Belief + rule',
          'rollout4':'MC rollout', 'search_d2':'Minimax d=2', 'mappo_global':'MAPPO global', 'ppo_local':'PPO local'}
TRAINING_SEEDS = (11, 22, 33)
MODEL_POLICIES = {'mappo_global':'centralized', 'ppo_local':'local'}


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def model_seed_pair(index):
    """Every nine seed pairs cover all 3x3 trained-model combinations once."""
    return TRAINING_SEEDS[index % 3], TRAINING_SEEDS[(index // 3) % 3]


def make_jobs(policies, pairs, seed_start, models):
    jobs = []
    for a, b in combinations(policies, 2):
        for index in range(pairs):
            a_seed, b_seed = model_seed_pair(index)
            for team in (0, 1):
                jobs.append({'a':a, 'b':b, 'seed':seed_start + index, 'candidate_team':team,
                             'a_training_seed':a_seed if a in MODEL_POLICIES else None,
                             'b_training_seed':b_seed if b in MODEL_POLICIES else None,
                             'models':str(models.resolve())})
    return jobs


class RandomAgent:
    def __init__(self, seed):
        self.rng = random.Random(seed)
    def choose_action(self, obs):
        return self.rng.choice(obs['legal_actions'])


class ObservationRolloutAgent:
    """Build a disposable sampled proxy from an observation, never receive the real Game.

    The original rollout policy subsequently resamples all hidden allocations.
    Its action comparisons and random-to-terminal continuations are unchanged.
    """
    def __init__(self, seed, samples=4):
        self.policy = BeliefRolloutAgent(samples=samples, seed=seed)
        self.seed = seed
    def choose_action(self, obs):
        sizes = {p['seat']:p['hand_count'] for p in obs['players'] if p['alive'] and p['seat'] != obs['viewer']}
        hands = sample_hidden_hands(visible_unseen_counts(obs), sizes,
                   known_cards_by_seat(obs.get('log', []), obs['viewer']), samples=1,
                   seed=self.seed + self.policy.decisions * 104729)[0]
        proxy = complete_observation(obs, hands, self.seed)
        # Reconstruction omits history for minimax; flat rollout needs the viewer's
        # exact known-card evidence as well. Restore only already-visible events.
        proxy.log = [{**deepcopy(event), "visible_to":[obs["viewer"]]} for event in obs.get("log", [])]
        return self.policy.choose_action(proxy)


@lru_cache(maxsize=12)
def load_actor(path):
    # Read-only greedy actors may share weights across seats; there is no private memory.
    from sgs2v2.agents.mappo.agent import MAPPOAgent
    return MAPPOAgent(path, deterministic=True)


def make_agent(name, seed, models, training_seed=None):
    if name == 'random':
        return RandomAgent(seed)
    if name in ('prior_fixed', 'belief_fixed'):
        return HeuristicAgent(inference_mode='deck_prior' if name == 'prior_fixed' else 'history_plus_state')
    if name == 'rollout4':
        return ObservationRolloutAgent(seed, samples=4)
    if name == 'search_d2':
        return BeliefSearchAgent(depth=2, samples=4, seed=seed, evaluator='material')
    if name in MODEL_POLICIES:
        checkpoint = Path(models) / f'{MODEL_POLICIES[name]}_seed{training_seed}.pt'
        return load_actor(str(checkpoint.resolve()))
    raise ValueError('Unknown policy: ' + name)


def seat_seed(seed, policy, seat):
    raw = f'round_robin_v1:{seed}:{policy}:{seat}'.encode()
    return int.from_bytes(hashlib.sha256(raw).digest()[:8], 'little')


def play(job):
    """One complete real game; output includes both teams' decision cost and search work."""
    if job['a'] in MODEL_POLICIES or job['b'] in MODEL_POLICIES:
        import torch
        torch.set_num_threads(1)
    game = Game(job['seed'])
    policies = {}
    names = {}
    for seat, player in enumerate(game.players):
        side = 'a' if player['team'] == job['candidate_team'] else 'b'
        name = job[side]
        names[seat] = name
        policies[seat] = make_agent(name, seat_seed(job['seed'], name, seat), job['models'],
                                   job[f'{side}_training_seed'])
    counts = {'a':Counter(), 'b':Counter()}
    seconds = {'a':0., 'b':0.}
    maximum = {'a':0., 'b':0.}
    started = time.perf_counter()
    decisions = 0
    while not game.terminal:
        seat = game.current
        side = 'a' if game.players[seat]['team'] == job['candidate_team'] else 'b'
        obs = game.observe(seat)
        policy = policies[seat]
        tick = time.perf_counter()
        action = policy.choose_action(obs)
        elapsed = time.perf_counter() - tick
        seconds[side] += elapsed
        maximum[side] = max(maximum[side], elapsed)
        counts[side]['decisions'] += 1
        counts[side]['choice_decisions'] += int(len(obs['legal_actions']) > 1)
        if names[seat] == 'search_d2':
            stats = policy.last_stats
            counts[side]['nodes'] += stats.nodes
            counts[side]['cutoffs'] += stats.cutoffs
            counts[side]['sampled_worlds'] += stats.worlds
        if action not in obs['legal_actions']:
            raise RuntimeError('Illegal policy action')
        game.step(action)
        decisions += 1
        if decisions > 10000:
            raise RuntimeError('Decision safety cap; do not silently record as a draw')
    outcome = 'draw' if game.winner is None else 'win' if game.winner == job['candidate_team'] else 'loss'
    return {'group':f'{job["a"]} vs {job["b"]}', 'seed':job['seed'],
            'candidate_team':job['candidate_team'], 'result':outcome,
            'score':{'win':1., 'loss':0., 'draw':.5}[outcome],
            'candidate_seconds':seconds['a'], 'candidate_decisions':counts['a']['decisions'],
            'opponent_seconds':seconds['b'], 'opponent_decisions':counts['b']['decisions'],
            'candidate_counts':dict(counts['a']), 'opponent_counts':dict(counts['b']),
            'candidate_max_decision_seconds':maximum['a'], 'opponent_max_decision_seconds':maximum['b'],
            'elapsed_seconds':time.perf_counter() - started, 'turns':game.turn_count,
            'decisions':decisions, 'a_training_seed':job['a_training_seed'],
            'b_training_seed':job['b_training_seed']}


def league_matrices(policies, summaries):
    import numpy as np
    size = len(policies)
    wins = np.full((size,size), np.nan)
    scores = np.full((size,size), np.nan)
    games = np.zeros((size,size),dtype=int)
    for group, result in summaries.items():
        a,b = group.split(' vs ')
        if a not in policies or b not in policies:
            raise ValueError('Unexpected matchup')
        i,j = policies.index(a),policies.index(b)
        n = result['games']
        games[i,j] = games[j,i] = n
        if n:
            wins[i,j], wins[j,i] = result['wins']/n,result['losses']/n
            scores[i,j] = (result['wins'] + .5 * result['draws'])/n
            scores[j,i] = (result['losses'] + .5 * result['draws'])/n
    return wins,scores,games


def figures(out, policies, summary):
    import numpy as np
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    wins,scores,games = league_matrices(policies, summary['summaries'])
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'pdf.fonttype':42})
    fig,ax = plt.subplots(figsize=(8,6.3))
    cmap = plt.get_cmap('RdYlBu').copy()
    cmap.set_bad('#ededed')
    im = ax.imshow(np.ma.masked_invalid(wins * 100),vmin=0,vmax=100,cmap=cmap)
    ax.set_xticks(range(len(policies)),[LABELS[p] for p in policies],rotation=35,ha='right')
    ax.set_yticks(range(len(policies)),[LABELS[p] for p in policies])
    for i in range(len(policies)):
        for j in range(len(policies)):
            if i == j:
                label = '-'
            elif np.isnan(wins[i,j]):
                label = ''
            else:
                label = f'{wins[i,j]*100:.1f}\n(n={games[i,j]})'
            ax.text(j,i,label,ha='center',va='center',fontsize=8,
                    color='white' if not np.isnan(wins[i,j]) and (wins[i,j]<.15 or wins[i,j]>.85) else '#202020')
    ax.set_ylabel('Row player')
    ax.set_title('Win rate (%)' + (' - partial' if summary['status'] != 'complete' else ''))
    fig.colorbar(im,ax=ax,shrink=.75)
    fig.tight_layout()
    for extension in ('png','pdf'):
        fig.savefig(out/f'win_matrix.{extension}',dpi=240)
    plt.close(fig)
    # Curves are descriptive cumulative averages over completed paired seeds.
    pair_rows = defaultdict(lambda:defaultdict(list))
    for path in (out/'games').glob('*.json'):
        row = json.loads(path.read_text())
        pair_rows[row['group']][row['seed']].append(row)
    fig,axes = plt.subplots(1,2,figsize=(10.5,4))
    latency = defaultdict(lambda:[0.,0])
    by_policy = defaultdict(list)
    for group, paired in sorted(pair_rows.items()):
        a,b = group.split(' vs ')
        blocks = []
        reverse_blocks = []
        for seed,part in sorted(paired.items()):
            if len(part) == 2 and {r['candidate_team'] for r in part} == {0,1}:
                blocks.append(sum(r['result']=='win' for r in part)/2)
                reverse_blocks.append(sum(r['result']=='loss' for r in part)/2)
            for r in part:
                latency[a][0] += r['candidate_seconds'];latency[a][1] += r['candidate_decisions']
                latency[b][0] += r['opponent_seconds'];latency[b][1] += r['opponent_decisions']
        if blocks:
            by_policy[a].append(blocks)
            by_policy[b].append(reverse_blocks)
    for policy in policies:
        parts=by_policy[policy]
        if len(parts)==len(policies)-1:
            common=min(map(len,parts))
            count=np.arange(1,common+1)
            curve=np.mean([np.cumsum(part[:common])/count for part in parts],axis=0)
            axes[0].plot(count,curve*100,lw=1.3,label=LABELS[policy])
    if axes[0].lines:
        axes[0].legend(frameon=False,fontsize=8,ncol=2)
    axes[0].set_xlabel('Completed pairs per opponent')
    axes[0].set_ylabel('Mean win rate vs field (%)')
    axes[0].set_ylim(0,100)
    available=[p for p in policies if latency[p][1]]
    if available:
        values=[max(1e-6,latency[p][0]/latency[p][1]*1000) for p in available]
        axes[1].bar(range(len(available)),values,color='#286c9b')
        axes[1].set_xticks(range(len(available)),[LABELS[p] for p in available],rotation=35,ha='right')
        axes[1].set_yscale('log')
    axes[1].set_ylabel('Decision time (ms, log scale)')
    for ax in axes:
        ax.grid(alpha=.2,axis='y');ax.spines[['top','right']].set_visible(False)
    fig.tight_layout()
    for extension in ('png','pdf'):
        fig.savefig(out/f'progress_and_cost.{extension}',dpi=240)
    plt.close(fig)


def write_report(out, policies, summary, plot=True):
    wins,scores,games = league_matrices(policies,summary['summaries'])
    serial = lambda matrix:[[None if math.isnan(float(v)) else float(v) for v in row] for row in matrix]
    atomic_json(out/'matrix.json',{'policies':policies,'win_rates':serial(wins),'score_rates':serial(scores),
                                 'games':games.tolist(),'score':'win=1,draw=0.5,loss=0; win rate counts draws as non-wins'})
    lines=['# Agent round robin','',f'Status: {summary["status"]}',
           f'Games: {summary["completed_games"]}/{summary["target_games"]}','',
           'Shared deal seeds, opposite team assignments. Three trained seeds per PPO variant; balanced 3x3 schedule.',
           'Each seat has an observation-only policy adapter. Rollout is flat random-to-terminal simulation, not MCTS.',
           'These are configured implementations with different computation budgets; results do not isolate algorithm alone.',
           'Intervals resample paired game seeds for the fixed model population, not an unlimited population of retrainings.',
           'Interim results can be affected by unfinished slow games; compare completed matchups.', '',
           '| Matchup | Games | A wins | Draws | B wins | A win rate | Paired 95% interval |',
           '|---|---:|---:|---:|---:|---:|---:|']
    for group,r in sorted(summary['summaries'].items()):
        ci=r.get('paired_win_95_ci')
        text=f'{ci[0]:.1%} to {ci[1]:.1%}' if ci else 'pending'
        lines.append(f'| {group} | {r["games"]} | {r["wins"]} | {r["draws"]} | {r["losses"]} | {r["win_rate"]:.1%} | {text} |')
    lines += ['', 'Matrix cells are row-player win rates. Off-diagonal rates sum to 1 minus draw rate.',
              'All-win/all-loss bootstrap intervals are degenerate empirical estimates, not certainty.',
              'Model SHA256 and code provenance: config.json. Model variants used: each game JSON.',
              'Figures: win_matrix.png/.pdf and progress_and_cost.png/.pdf.']
    (out/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    if plot and summary['summaries']:
        figures(out,policies,summary)


atomic_json = retry_writer(matched_runner.atomic_json)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--models',type=Path,required=True)
    parser.add_argument('--pairs',type=int,default=180)
    parser.add_argument('--seed',type=int,default=104200000)
    parser.add_argument('--workers',type=int,default=6)
    parser.add_argument('--policies',nargs='+',choices=POLICIES,default=list(POLICIES))
    parser.add_argument('--resume',action='store_true')
    args=parser.parse_args()
    if min(args.pairs,args.workers)<=0 or args.pairs%9 or len(set(args.policies))!=len(args.policies) or len(args.policies)<2:
        parser.error('Use unique policies and positive pairs divisible by nine (balanced trained-seed schedule)')
    args.out=args.out.resolve()
    args.models=args.models.resolve()
    models={}
    for policy in args.policies:
        if policy in MODEL_POLICIES:
            for seed in TRAINING_SEEDS:
                path=args.models/f'{MODEL_POLICIES[policy]}_seed{seed}.pt'
                models[path.name]=sha256(path)
    config={'pairs':args.pairs,'seed':args.seed,'policies':args.policies,'models_sha256':models,
            'model_population':'final 1,000,448-step Actors; all three training seeds; no best-checkpoint selection',
            'model_seed_schedule':'3x3 combinations repeated; same model on both allied seats; swapped team paired games',
            'heuristic_parameters':asdict(AgentParams()),'prior_fixed':'deck_prior + unchanged fixed scorer',
            'belief_fixed':'history_plus_state + unchanged fixed scorer; no learned calibration',
            'rollout4':'4 hidden completions per root action, all seats uniformly random legal continuations to terminal',
            'search_d2':'4 posterior worlds; exact full-width team minimax/alpha-beta; 2 engine decision edges; material evaluator',
            'information_boundary':'all adapters accept only current-seat observations; seat policies have separate private state',
            'workers':args.workers,'torch_threads_per_worker':1,'draw_score':.5,
            'order':'seeded shuffled games; per-policy, per-seat RNG independent from the actual engine RNG'}
    last_plot=[0.]
    def reporting_write(path,data):
        atomic_json(path,data)
        if Path(path).name=='summary.json':
            now=time.perf_counter()
            should_plot=data['status']=='complete' or now-last_plot[0]>180
            write_report(args.out,args.policies,data,should_plot)
            if should_plot:last_plot[0]=now
    matched_runner.atomic_json=reporting_write
    jobs=make_jobs(args.policies,args.pairs,args.seed,args.models)
    rows=matched_runner.run_matched(args.out,config,jobs,play,args.workers,args.resume)
    # Preserve a compact model-seed breakdown to expose unusually strong/weak checkpoints.
    variants=defaultdict(list)
    for row in rows:
        variants[f'{row["group"]}: A seed={row["a_training_seed"]}, B seed={row["b_training_seed"]}'].append(row)
    atomic_json(args.out/'model_seed_breakdown.json',{key:matched_runner.summarize(part,True) for key,part in sorted(variants.items())})


if __name__=='__main__':
    main()
