"""Enhanced single-observer ISMCTS with deductive beliefs and fast fixed-rule rollouts.

Combines three modular, observation-only upgrades without altering legacy MCTS classes:
1. Deductive negative-evidence posterior worlds (``no_dodge``, ``no_response_kill``,
   unrescued ally ``death``, auto-skipped play phases).
2. Fast ``FixedRuleAgent`` tree-external continuation (skipping 17-card hypergeometric
   recomputation and full physical-inventory copying inside simulated tails).
3. Prior-ordered unvisited expansion and optional judgment-aware leaf evaluation
   (``material_judgment``).
"""
from __future__ import annotations

from copy import deepcopy
import math
import random

from sgs2v2.agents.baselines.fixed import FixedRuleAgent
from sgs2v2.agents.mcts.agent import Node, action_key, root_action_priors, select_edge
from sgs2v2.agents.mcts.common import PosteriorWorlds, SimulationAgentBase, observe_transition_key
from sgs2v2.agents.rollout.timed import SoftTimeBudgetBase
from sgs2v2.physical import PhysicalGame


class FixedRuleContinuationMixin:
    """Fast observation-only FixedRuleAgent continuation for simulated rollouts."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.continuation_policy = FixedRuleAgent()
        self.last_continuation_counts = {}

    def begin(self, obs):
        seed = super().begin(obs)
        self.last_continuation_counts = {"steps": 0, "rule_choices": 0, "forced": 0}
        return seed

    def random_tail(self, game, depth, rng):
        prev_record = getattr(game, "record_log", True)
        if hasattr(game, "record_log"):
            game.record_log = False
        try:
            while (not game.terminal and depth < self.horizon
                   and self.last_stats.engine_steps < self.budget):
                actions = game.legal_actions()
                if len(actions) == 1:
                    action = actions[0]
                    self.last_continuation_counts["forced"] += 1
                else:
                    if isinstance(game, PhysicalGame):
                        observation = game.observe(
                            game.current, include_details=False, legal_actions=actions
                        )
                    else:
                        observation = game.observe(game.current, legal_actions=actions)
                    action = self.continuation_policy.choose_action(observation)
                    self.last_continuation_counts["rule_choices"] += 1
                if action not in actions:
                    raise RuntimeError("Continuation policy selected an illegal action")
                self.step(game, action)
                self.last_continuation_counts["steps"] += 1
                game.log.clear()
                depth += 1
        finally:
            if hasattr(game, "record_log"):
                game.record_log = prev_record
        return depth

    def diagnostics(self):
        result = super().diagnostics()
        result["continuation"] = {
            "policy": "fixed_rule_fast",
            "counts": dict(self.last_continuation_counts),
        }
        return result


def blended_root_priors(obs, temperature: float = 4.0) -> dict[str, float]:
    """Observation-only root priors blending heuristic scores with FixedRule preference."""
    priors = root_action_priors(obs, temperature=temperature)
    fixed_action = FixedRuleAgent().choose_action(obs)
    fixed_key = action_key(fixed_action)
    if fixed_key in priors:
        # Boost the fixed-rule choice modestly without collapsing exploration.
        priors = {k: 0.7 * v + (0.3 if k == fixed_key else 0.0) for k, v in priors.items()}
        total = sum(priors.values())
        priors = {k: v / total for k, v in priors.items()}
    return priors


class EnhancedInformationSetMCTSAgent(FixedRuleContinuationMixin, SimulationAgentBase):
    """Step-budgeted ISMCTS with deductive posterior worlds and fast FixedRule rollouts."""

    def __init__(
        self,
        budget: int = 4096,
        horizon: int = 24,
        seed: int = 1,
        evaluator: str = "material_judgment",
        exploration: float = math.sqrt(2.0),
        root_prior_strength: float = 1.0,
        deductive: bool = True,
        prior_ordered_expansion: bool = True,
    ):
        super().__init__(budget, horizon, seed, evaluator)
        if not math.isfinite(exploration) or exploration < 0:
            raise ValueError("exploration must be finite and nonnegative")
        if not math.isfinite(root_prior_strength) or root_prior_strength < 0:
            raise ValueError("root_prior_strength must be finite and nonnegative")
        self.exploration = exploration
        self.root_prior_strength = root_prior_strength
        self.deductive = bool(deductive)
        self.prior_ordered_expansion = bool(prior_ordered_expansion)
        self.last_root = None

    def choose_action(self, obs):
        seed = self.begin(obs)
        root = self.last_root = Node()
        self.last_stats.tree_nodes = 1
        actions = obs["legal_actions"]
        if len(actions) == 1:
            self.finish()
            return actions[0]
        priors = blended_root_priors(obs) if self.root_prior_strength > 0 else None
        worlds = PosteriorWorlds(obs, seed, deductive=self.deductive)
        rng = random.Random(seed ^ 0x13C75)
        while self.last_stats.engine_steps < self.budget:
            game = worlds.sample(self.last_stats.simulations)
            node = root
            nodes, edges = [root], []
            depth = 0
            while not game.terminal and depth < self.horizon and self.last_stats.engine_steps < self.budget:
                before_edges = len(node.edges)
                is_root = node is root
                edge, expanded = select_edge(
                    node,
                    game.legal_actions(),
                    game.players[game.current]["team"] == obs["team"],
                    rng,
                    self.exploration,
                    priors if is_root else None,
                    self.root_prior_strength if is_root else 0.0,
                    prior_ordered_expansion=self.prior_ordered_expansion if is_root else False,
                )
                self.last_stats.tree_edges += len(node.edges) - before_edges
                edges.append(edge)
                self.step(game, edge.action)
                depth += 1
                self.last_stats.tree_selection_steps += 1
                self.last_stats.maximum_tree_depth = max(self.last_stats.maximum_tree_depth, depth)
                if game.terminal:
                    break
                outcome = observe_transition_key(game, obs["viewer"])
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
            value = self.finish_simulation(game, depth, obs["team"])
            for visited in nodes:
                visited.visits += 1
            for visited in edges:
                visited.visits += 1
                visited.value_sum += value
        self.last_stats.visited_root_actions = sum(edge.visits > 0 for edge in root.edges.values())
        self.last_scores = [
            {
                "action": deepcopy(action),
                "visits": root.edges[action_key(action)].visits if action_key(action) in root.edges else 0,
                "value": (
                    root.edges[action_key(action)].value_sum / root.edges[action_key(action)].visits
                    if action_key(action) in root.edges and root.edges[action_key(action)].visits
                    else None
                ),
                "availability": root.edges[action_key(action)].availability if action_key(action) in root.edges else 0,
                **({"prior": priors.get(action_key(action))} if priors else {}),
            }
            for action in actions
        ]
        index = max(
            range(len(actions)),
            key=lambda i: (
                self.last_scores[i]["visits"],
                self.last_scores[i]["value"] if self.last_scores[i]["value"] is not None else -1.0,
                -i,
            ),
        )
        self.finish()
        return actions[index]


class TimedEnhancedISMCTSAgent(FixedRuleContinuationMixin, SoftTimeBudgetBase):
    """Wall-clock budgeted ISMCTS with deductive posterior worlds and fast FixedRule rollouts."""

    def __init__(
        self,
        seconds: float = 0.25,
        horizon: int = 24,
        seed: int = 1,
        evaluator: str = "material_judgment",
        exploration: float = math.sqrt(2.0),
        root_prior_strength: float = 1.0,
        deductive: bool = True,
        prior_ordered_expansion: bool = True,
    ):
        super().__init__(seconds, horizon, seed, evaluator)
        if not math.isfinite(exploration) or exploration < 0:
            raise ValueError("exploration must be finite and nonnegative")
        if not math.isfinite(root_prior_strength) or root_prior_strength < 0:
            raise ValueError("root_prior_strength must be finite and nonnegative")
        self.exploration = exploration
        self.root_prior_strength = root_prior_strength
        self.deductive = bool(deductive)
        self.prior_ordered_expansion = bool(prior_ordered_expansion)
        self.last_root = None

    def choose_action(self, obs):
        seed = self.begin(obs)
        root = self.last_root = Node()
        self.last_stats.tree_nodes = 1
        actions = obs["legal_actions"]
        if len(actions) == 1:
            self.finish()
            return actions[0]
        priors = blended_root_priors(obs) if self.root_prior_strength > 0 else None
        worlds = PosteriorWorlds(obs, seed, deductive=self.deductive)
        rng = random.Random(seed ^ 0x13C75)
        while self.continue_sampling():
            game = worlds.sample(self.last_stats.simulations)
            node = root
            nodes, edges = [root], []
            depth = 0
            while not game.terminal and depth < self.horizon:
                before = len(node.edges)
                is_root = node is root
                edge, expanded = select_edge(
                    node,
                    game.legal_actions(),
                    game.players[game.current]["team"] == obs["team"],
                    rng,
                    self.exploration,
                    priors if is_root else None,
                    self.root_prior_strength if is_root else 0.0,
                    prior_ordered_expansion=self.prior_ordered_expansion if is_root else False,
                )
                self.last_stats.tree_edges += len(node.edges) - before
                edges.append(edge)
                self.step(game, edge.action)
                depth += 1
                self.last_stats.tree_selection_steps += 1
                self.last_stats.maximum_tree_depth = max(self.last_stats.maximum_tree_depth, depth)
                if game.terminal:
                    break
                outcome = observe_transition_key(game, obs["viewer"])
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
            value = self.finish_simulation(game, depth, obs["team"])
            for visited in nodes:
                visited.visits += 1
            for visited in edges:
                visited.visits += 1
                visited.value_sum += value
        self.last_stats.visited_root_actions = sum(edge.visits > 0 for edge in root.edges.values())
        self.last_scores = []
        for action in actions:
            edge = root.edges.get(action_key(action))
            self.last_scores.append(
                {
                    "action": deepcopy(action),
                    "visits": edge.visits if edge else 0,
                    "value": edge.value_sum / edge.visits if edge and edge.visits else None,
                    "availability": edge.availability if edge else 0,
                    **({"prior": priors.get(action_key(action))} if priors else {}),
                }
            )
        index = max(
            range(len(actions)),
            key=lambda i: (
                self.last_scores[i]["visits"],
                self.last_scores[i]["value"] if self.last_scores[i]["value"] is not None else -1.0,
                -i,
            ),
        )
        self.finish()
        return actions[index]
