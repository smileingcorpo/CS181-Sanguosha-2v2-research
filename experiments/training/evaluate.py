"""Disjoint, paired-team evaluations of an observation-only Actor."""
from dataclasses import replace
import time
import torch
from sgs2v2.engine import Game
from sgs2v2.agents.baselines import FixedRuleAgent
from sgs2v2.agents.probability.agent import AgentParams, HeuristicAgent
from sgs2v2.agents.probability.structured_fixed import StructuredProbabilityFixedAgent, StructuralParams
from sgs2v2.agents.mappo.features import codec_for_version, ruleset_for_version
from sgs2v2.agents.mappo.networks import distribution
from experiments.evaluation.benchmark_belief_rollout import summarize


@torch.no_grad()
def evaluate_actor(actor, pairs=50, seed=90000000, device='cpu', opponent='balanced', deterministic=True, return_rows=False):
    codec = codec_for_version(getattr(actor, 'feature_version', 1))
    ruleset = ruleset_for_version(codec.FEATURE_VERSION)
    if opponent not in ('balanced','aggressive','fixed','random','structure_111'): raise ValueError('Unknown evaluation opponent')
    if opponent=='structure_111' and ruleset!='v0.3':raise ValueError('structure_111 requires v0.3')
    rival = FixedRuleAgent() if opponent == 'fixed' else HeuristicAgent() if opponent == 'balanced' else HeuristicAgent(replace(AgentParams(), kill_damage=2.6, low_hp_bonus=3.4)) if opponent == 'aggressive' else None
    rows = []
    tick = time.perf_counter()
    for offset in range(pairs):
        for team in (0, 1):
            game = Game(seed + offset, ruleset=ruleset)
            rivals = None
            if opponent=='structure_111':
                rivals={p['seat']:StructuredProbabilityFixedAgent(
                    StructuralParams(corrected=True,open_candidates=True,overflow=True),samples=32,
                    seed=(seed+offset)*1009+p['seat']*7919)
                    for p in game.players if p['team']!=team}
            decisions = 0
            candidate_decisions = 0
            candidate_seconds = 0.
            while not game.terminal:
                obs = game.observe(game.current)
                if game.players[game.current]['team'] == team:
                    action_tick = time.perf_counter()
                    d = distribution(actor, [codec.encode_observation(obs)], [codec.encode_actions(obs)], device)
                    index = d.logits.argmax(-1) if deterministic else d.sample()
                    action = obs['legal_actions'][int(index.item())]
                    candidate_decisions += 1
                    candidate_seconds += time.perf_counter() - action_tick
                else:
                    agent = rivals[game.current] if rivals is not None else rival
                    action = agent.choose_action(obs) if agent is not None else game.policy_rng.choice(obs['legal_actions'])
                game.step(action)
                decisions += 1
                if decisions > 10000:
                    raise RuntimeError('Evaluation safety cap exceeded; not a draw')
            outcome = 'draw' if game.winner is None else 'win' if game.winner == team else 'loss'
            rows.append({'seed':seed + offset,'candidate_team':team,'result':outcome,
                         'score':{'win':1.,'draw':.5,'loss':0.}[outcome], 'turns':game.turn_count,
                         'elapsed_seconds':0., 'candidate_decisions':candidate_decisions, 'candidate_seconds':candidate_seconds})
    result = summarize(rows, seed)
    result.update(ruleset=ruleset, opponent=opponent, deterministic=deterministic, elapsed_seconds=time.perf_counter()-tick)
    if return_rows:result['rows']=rows
    return result
