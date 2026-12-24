"""Soft wall-clock budgets for flat Monte Carlo and single-observer ISMCTS.

Check the clock at complete-simulation boundaries, completing at least one
simulation per nonforced decision. No partial simulation is labelled a terminal
result. One simulation plus result-selection overhead can overrun the target;
benchmark actual wall and CPU times instead of claiming a hard realtime cap.
Original equal-engine-step implementations remain unchanged.
"""
from __future__ import annotations
from copy import deepcopy
import math
import random
import time

from sgs2v2.agents.mcts.common import SimulationAgentBase, PosteriorWorlds, observe_transition_key
from sgs2v2.agents.mcts.agent import Node, action_key, select_edge
from sgs2v2.agents.rollout.continuation import RuleContinuationMixin


class SoftTimeBudgetBase(SimulationAgentBase):
    def __init__(self, seconds=.5, horizon=128, seed=1, evaluator="material"):
        if isinstance(seconds, bool) or not isinstance(seconds, (int, float)) or not math.isfinite(seconds) or seconds <= 0:
            raise ValueError("seconds must be finite and positive")
        # Only the wall-clock target stops sampling. The inherited integer guard
        # is an unreachable safety check, not a second experimental work budget.
        super().__init__(budget=2**63 - 1, horizon=horizon, seed=seed, evaluator=evaluator)
        self.seconds = float(seconds)

    def begin(self, obs):
        seed = super().begin(obs)
        self.deadline = self._tick + self.seconds
        return seed

    def continue_sampling(self):
        return self.last_stats.simulations == 0 or time.perf_counter() < self.deadline

    def diagnostics(self):
        result = super().diagnostics()
        result["time_budget"] = {"target_seconds": self.seconds,
            "mode": "soft_complete_simulation_boundaries_minimum_one",
            "overrun_seconds": max(0., self.last_stats.elapsed_seconds - self.seconds)}
        return result


class TimedFlatRolloutAgent(SoftTimeBudgetBase):
    def choose_action(self, obs):
        seed = self.begin(obs)
        actions = obs["legal_actions"]
        if len(actions) == 1:
            self.finish()
            return actions[0]
        worlds = PosteriorWorlds(obs, seed)
        rng = random.Random(seed ^ 0x13C75)
        order = list(range(len(actions)))
        rng.shuffle(order)
        visits = [0] * len(actions)
        totals = [0.] * len(actions)
        while self.continue_sampling():
            index = order[self.last_stats.simulations % len(actions)]
            game = worlds.sample(self.last_stats.simulations)
            self.step(game, actions[index])
            game.log.clear()
            depth = self.random_tail(game, 1, rng)
            value = self.finish_simulation(game, depth, obs["team"])
            visits[index] += 1
            totals[index] += value
        self.last_stats.visited_root_actions = sum(n > 0 for n in visits)
        self.last_scores = [{"action": deepcopy(action), "visits": n,
                             "value": total / n if n else None}
                            for action, n, total in zip(actions, visits, totals)]
        index = max(range(len(actions)), key=lambda i: (totals[i] / visits[i] if visits[i] else -1., -i))
        self.finish()
        return actions[index]


class TimedInformationSetMCTSAgent(SoftTimeBudgetBase):
    def __init__(self, seconds=.5, horizon=128, seed=1, evaluator="material", exploration=math.sqrt(2.)):
        super().__init__(seconds, horizon, seed, evaluator)
        if not math.isfinite(exploration) or exploration < 0:
            raise ValueError("exploration must be finite and nonnegative")
        self.exploration = exploration
        self.last_root = None

    def choose_action(self, obs):
        seed = self.begin(obs)
        root = self.last_root = Node()
        self.last_stats.tree_nodes = 1
        actions = obs["legal_actions"]
        if len(actions) == 1:
            self.finish()
            return actions[0]
        worlds = PosteriorWorlds(obs, seed)
        rng = random.Random(seed ^ 0x13C75)
        while self.continue_sampling():
            game = worlds.sample(self.last_stats.simulations)
            node = root
            nodes, edges = [root], []
            depth = 0
            while not game.terminal and depth < self.horizon:
                before = len(node.edges)
                edge, expanded = select_edge(node, game.legal_actions(),
                    game.players[game.current]["team"] == obs["team"], rng, self.exploration)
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
            self.last_scores.append({"action": deepcopy(action), "visits": edge.visits if edge else 0,
                "value": edge.value_sum / edge.visits if edge and edge.visits else None,
                "availability": edge.availability if edge else 0})
        index = max(range(len(actions)), key=lambda i: (self.last_scores[i]["visits"],
            self.last_scores[i]["value"] if self.last_scores[i]["value"] is not None else -1., -i))
        self.finish()
        return actions[index]


class TimedRuleGuidedFlatRolloutAgent(RuleContinuationMixin, TimedFlatRolloutAgent):
    """Flat root selection with unchanged fixed-rule state-only continuation."""


class TimedRuleGuidedInformationSetMCTSAgent(RuleContinuationMixin, TimedInformationSetMCTSAgent):
    """Availability UCT with unchanged fixed-rule state-only continuation."""
