"""Shared work budget, posterior worlds and leaf values for MC comparisons.

An engine step is one explicit legal decision, including responses and discards.
The horizon is per simulation, NOT the real game; a truncated simulation receives
an explicitly labelled positional estimate, never a fabricated terminal draw.
"""
from __future__ import annotations
from dataclasses import dataclass, asdict
import math
import time
from sgs2v2.agents.probability.agent import visible_unseen_counts
from sgs2v2.agents.search.agent import EVALUATORS, complete_observation, evaluate_state
from sgs2v2.engine import Game
from sgs2v2.inference.belief_sampling import sample_hidden_hands
from sgs2v2.inference.behavioral_beliefs import deductive_slot_caps, sample_hidden_hands_deductive
from sgs2v2.inference.private_card_knowledge import known_cards_by_seat


@dataclass
class SimulationStats:
    engine_steps: int = 0
    simulations: int = 0
    terminal_simulations: int = 0
    truncated_simulations: int = 0
    horizon_truncations: int = 0
    budget_truncations: int = 0
    tree_nodes: int = 0
    tree_edges: int = 0
    tree_selection_steps: int = 0
    root_actions: int = 0
    visited_root_actions: int = 0
    maximum_tree_depth: int = 0
    elapsed_seconds: float = 0.
    cpu_seconds: float = 0.


class PosteriorWorlds:
    def __init__(self, observation, seed, deductive=False):
        self.obs = observation
        self.seed = seed
        self.deductive = bool(deductive)
        self.unseen = visible_unseen_counts(observation)
        self.sizes = {p['seat']:p['hand_count'] for p in observation['players']
                      if p['alive'] and p['seat'] != observation['viewer']}
        self.known = known_cards_by_seat(observation.get('log', []), observation['viewer'])
        self.caps = (
            deductive_slot_caps(
                observation.get('log', []),
                observation['viewer'],
                tuple(observation.get('card_counts', ())) or None,
            )
            if self.deductive else {}
        )

    def sample(self, index):
        seed = self.seed + index * 1000003
        if self.deductive and self.caps:
            hands = sample_hidden_hands_deductive(
                self.unseen, self.sizes, self.known, self.caps, samples=1, seed=seed
            )[0]
        else:
            hands = sample_hidden_hands(self.unseen, self.sizes, self.known, samples=1, seed=seed)[0]
        return complete_observation(self.obs, hands, seed)


def simulation_value(game, team, evaluator='material'):
    # Terminal win/draw/loss = 1/.5/0; nonterminal is in [.025,.975].
    return .5 + .5 * evaluate_state(game, team, evaluator)


def observe_transition_key(game, viewer):
    """A root-observer information key, without deck or anyone else's hand.

    Tree ancestry carries earlier events. The simulator log contains only events
    since the previous tree edge. Public random outcomes and the observer's own
    new private cards branch separately; opponents' private draws do not.
    """
    import json
    observation = game.observe(viewer, legal_actions=[]) if isinstance(game, Game) else game.observe(viewer)
    observation.pop('legal_actions', None)
    observation['players'][viewer]['hand'].sort()
    return json.dumps(observation, sort_keys=True, separators=(',', ':'))


class SimulationAgentBase:
    def __init__(self, budget=4096, horizon=128, seed=1, evaluator='material'):
        for name, value in [('budget', budget), ('horizon', horizon)]:
            if type(value) is not int or value <= 0:
                raise ValueError(name + ' must be a positive integer')
        if type(seed) is not int or seed < 0:
            raise ValueError('seed must be a nonnegative integer')
        if evaluator not in EVALUATORS:
            raise ValueError('Unknown evaluator')
        self.budget, self.horizon, self.seed, self.evaluator = budget, horizon, seed, evaluator
        self.decisions = 0
        self.last_stats = SimulationStats()
        self.last_scores = []

    def begin(self, obs):
        if obs['terminal'] or obs['current_player'] != obs['viewer'] or not obs['legal_actions']:
            raise ValueError('Need the current player nonterminal observation')
        self.last_stats = SimulationStats(root_actions=len(obs['legal_actions']))
        self.last_scores = []
        self._tick, self._cpu_tick = time.perf_counter(), time.process_time()
        seed = self.seed + self.decisions * 104729
        self.decisions += 1
        return seed

    def step(self, game, action):
        if self.last_stats.engine_steps >= self.budget:
            raise RuntimeError('Simulation budget exceeded')
        if isinstance(game, Game):
            game.step(action, return_obs=False)
        else:
            game.step(action)
        self.last_stats.engine_steps += 1

    def random_tail(self, game, depth, rng):
        prev_record = getattr(game, 'record_log', True)
        if hasattr(game, 'record_log'):
            game.record_log = False
        try:
            while not game.terminal and depth < self.horizon and self.last_stats.engine_steps < self.budget:
                self.step(game, rng.choice(game.legal_actions()))
                game.log.clear()  # Random continuation never reads history.
                depth += 1
        finally:
            if hasattr(game, 'record_log'):
                game.record_log = prev_record
        return depth

    def finish_simulation(self, game, depth, team):
        stats = self.last_stats
        stats.simulations += 1
        if game.terminal:
            stats.terminal_simulations += 1
        else:
            stats.truncated_simulations += 1
            stats.horizon_truncations += int(depth >= self.horizon)
            stats.budget_truncations += int(stats.engine_steps >= self.budget)
        value = simulation_value(game, team, self.evaluator)
        if not math.isfinite(value) or not 0 <= value <= 1:
            raise RuntimeError('Invalid simulated value')
        return value

    def finish(self):
        self.last_stats.elapsed_seconds = time.perf_counter() - self._tick
        self.last_stats.cpu_seconds = time.process_time() - self._cpu_tick

    def diagnostics(self):
        return {'stats':asdict(self.last_stats), 'scores':self.last_scores}
