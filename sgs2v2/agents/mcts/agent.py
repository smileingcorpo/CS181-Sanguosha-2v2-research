"""Single-root-observer ISMCTS variant with legal-action availability UCT.

Every simulation redeterminizes from the root observation. Action statistics are
shared across compatible worlds, with observable outcomes branching separately.
Allied nodes maximize root-team utility, opposing nodes maximize its complement.
This is a basic single-observer approximation, not an information-set equilibrium
solver: non-root decision-makers do not have their own private information trees.
An optional root-only action prior is opt-in; default prior strength zero retains
the historical selection behavior.
"""
from __future__ import annotations
from copy import deepcopy
from dataclasses import dataclass, field
import json
import math
import random
from .common import SimulationAgentBase, PosteriorWorlds, observe_transition_key
from sgs2v2.agents.probability.agent import HeuristicAgent, observe_beliefs


def action_key(action):
    return json.dumps(action, sort_keys=True, separators=(',', ':'))


@dataclass
class Edge:
    action: dict
    visits: int = 0
    value_sum: float = 0.
    availability: int = 0
    outcomes: dict = field(default_factory=dict)


@dataclass
class Node:
    visits: int = 0
    edges: dict = field(default_factory=dict)


def select_edge(node, actions, maximizing, rng, exploration=math.sqrt(2.),
                priors=None, prior_strength=0., prior_ordered_expansion=False):
    """Availability increments only when an action is legal in this sampled world."""
    legal = []
    for action in actions:
        key = action_key(action)
        if key not in node.edges:
            node.edges[key] = Edge(deepcopy(action))
        edge = node.edges[key]
        edge.availability += 1
        legal.append(edge)
    unvisited = [edge for edge in legal if edge.visits == 0]
    if unvisited:
        if prior_ordered_expansion and priors:
            return max(unvisited, key=lambda e: priors.get(action_key(e.action), 0.)), True
        return rng.choice(unvisited), True
    def score(edge):
        mean = edge.value_sum / edge.visits
        exploitation = mean if maximizing else 1. - mean
        prior = (priors or {}).get(action_key(edge.action), 0.)
        return (exploitation
                + exploration * math.sqrt(math.log(max(1, edge.availability)) / edge.visits)
                + prior_strength * prior * math.sqrt(node.visits + 1) / (1 + edge.visits))
    return max(legal, key=score), False


def root_action_priors(obs, temperature=4.):
    """Softmax fixed-rule preferences using only the actual root observation."""
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError('prior temperature must be finite and positive')
    policy = HeuristicAgent(inference_mode='state_only')
    beliefs = observe_beliefs(obs, mode='state_only')
    actions = obs['legal_actions']
    scores = [policy.score_action(obs, action, beliefs) for action in actions]
    maximum = max(scores)
    weights = [math.exp(max(-60., (score - maximum) / temperature)) for score in scores]
    total = sum(weights)
    return {action_key(action): weight / total for action, weight in zip(actions, weights)}


class InformationSetMCTSAgent(SimulationAgentBase):
    def __init__(self, budget=4096, horizon=128, seed=1, evaluator='material',
                 exploration=math.sqrt(2.), root_prior_strength=0.):
        super().__init__(budget, horizon, seed, evaluator)
        if not math.isfinite(exploration) or exploration < 0:
            raise ValueError('exploration must be finite and nonnegative')
        if not math.isfinite(root_prior_strength) or root_prior_strength < 0:
            raise ValueError('root_prior_strength must be finite and nonnegative')
        self.exploration = exploration
        self.root_prior_strength = root_prior_strength
        self.last_root = None

    def choose_action(self, obs):
        seed = self.begin(obs)
        root = self.last_root = Node()
        self.last_stats.tree_nodes = 1
        actions = obs['legal_actions']
        if len(actions) == 1:
            self.finish()
            return actions[0]
        priors = root_action_priors(obs) if self.root_prior_strength > 0 else None
        worlds = PosteriorWorlds(obs, seed)
        rng = random.Random(seed ^ 0x13C75)
        while self.last_stats.engine_steps < self.budget:
            game = worlds.sample(self.last_stats.simulations)
            node = root
            nodes, edges = [root], []
            depth = 0
            while not game.terminal and depth < self.horizon and self.last_stats.engine_steps < self.budget:
                before_edges = len(node.edges)
                edge, expanded = select_edge(node, game.legal_actions(),
                           game.players[game.current]['team'] == obs['team'], rng,
                           self.exploration, priors if node is root else None,
                           self.root_prior_strength if node is root else 0.)
                self.last_stats.tree_edges += len(node.edges) - before_edges
                edges.append(edge)
                self.step(game, edge.action)
                depth += 1
                self.last_stats.tree_selection_steps += 1
                self.last_stats.maximum_tree_depth = max(self.last_stats.maximum_tree_depth, depth)
                if game.terminal:
                    break
                outcome = observe_transition_key(game, obs['viewer'])
                game.log.clear()
                new_outcome = outcome not in edge.outcomes
                if new_outcome:
                    edge.outcomes[outcome] = Node()
                    self.last_stats.tree_nodes += 1
                node = edge.outcomes[outcome]
                nodes.append(node)
                if expanded or new_outcome:
                    break
            depth = self.random_tail(game, depth, rng)
            value = self.finish_simulation(game, depth, obs['team'])
            for visited in nodes:
                visited.visits += 1
            for visited in edges:
                visited.visits += 1
                visited.value_sum += value
        self.last_stats.visited_root_actions = sum(edge.visits > 0 for edge in root.edges.values())
        self.last_scores = [{'action':deepcopy(action),
                             'visits':root.edges[action_key(action)].visits if action_key(action) in root.edges else 0,
                             'value':root.edges[action_key(action)].value_sum / root.edges[action_key(action)].visits
                                     if action_key(action) in root.edges and root.edges[action_key(action)].visits else None,
                             'availability':root.edges[action_key(action)].availability if action_key(action) in root.edges else 0,
                             **({'prior':priors.get(action_key(action))} if priors else {})}
                            for action in actions]
        # The standard robust-child rule selects visits first, then estimated value.
        index = max(range(len(actions)), key=lambda i:(self.last_scores[i]['visits'],
                     self.last_scores[i]['value'] if self.last_scores[i]['value'] is not None else -1., -i))
        self.finish()
        return actions[index]
