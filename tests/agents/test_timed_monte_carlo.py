"""Soft-time stopping, completed simulations and preservation of MC policies."""
from copy import deepcopy
import math
import time
import unittest
from unittest.mock import patch

from sgs2v2.engine import Game
from sgs2v2.agents.rollout.timed import (TimedFlatRolloutAgent, TimedInformationSetMCTSAgent,
    TimedRuleGuidedFlatRolloutAgent, TimedRuleGuidedInformationSetMCTSAgent, SoftTimeBudgetBase)
from sgs2v2.agents.rollout.budgeted import BudgetedFlatRolloutAgent
from sgs2v2.agents.mcts.agent import InformationSetMCTSAgent

CLASSES = (TimedFlatRolloutAgent, TimedInformationSetMCTSAgent,
           TimedRuleGuidedFlatRolloutAgent, TimedRuleGuidedInformationSetMCTSAgent)


class TimedMonteCarloTests(unittest.TestCase):
    def test_invalid_time_and_inherited_parameters(self):
        for cls in CLASSES:
            for value in (0, -1, True, float("nan"), float("inf"), "1"):
                with self.assertRaises(ValueError):
                    cls(seconds=value)
            for kwargs in ({"horizon": 0}, {"seed": -1}, {"evaluator": "bad"}):
                with self.assertRaises(ValueError):
                    cls(**kwargs)
        for value in (-1, float("inf"), float("nan")):
            with self.assertRaises(ValueError):
                TimedInformationSetMCTSAgent(exploration=value)

    def test_stop_clock_is_soft_and_minimum_one_simulation(self):
        a = TimedFlatRolloutAgent(seconds=.1)
        a.deadline = 10.
        with patch("sgs2v2.agents.rollout.timed.time.perf_counter", return_value=11.):
            self.assertTrue(a.continue_sampling())
            a.last_stats.simulations = 1
            self.assertFalse(a.continue_sampling())
        with patch("sgs2v2.agents.rollout.timed.time.perf_counter", return_value=9.):
            self.assertTrue(a.continue_sampling())

    def test_each_real_search_finishes_and_backpropagates_whole_simulations(self):
        obs = Game(42).observe(0)
        for cls in CLASSES:
            a = cls(seconds=.002, horizon=8, seed=71)
            start = time.perf_counter()
            action = a.choose_action(obs)
            actual = time.perf_counter() - start
            stat = a.last_stats
            self.assertIn(action, obs["legal_actions"])
            self.assertGreaterEqual(stat.simulations, 1)
            self.assertEqual(sum(r["visits"] for r in a.last_scores), stat.simulations)
            self.assertEqual(stat.simulations, stat.terminal_simulations + stat.truncated_simulations)
            self.assertEqual(stat.budget_truncations, 0)
            self.assertGreaterEqual(actual, .002)
            self.assertGreaterEqual(a.diagnostics()["time_budget"]["overrun_seconds"], 0.)
            if isinstance(a, TimedInformationSetMCTSAgent):
                self.assertEqual(a.last_root.visits, stat.simulations)
            if hasattr(a, "last_continuation_counts"):
                c = a.last_continuation_counts
                self.assertEqual(c["steps"], c["rule_choices"] + c["forced"])
                prefix = stat.tree_selection_steps if isinstance(a, TimedInformationSetMCTSAgent) else stat.simulations
                self.assertEqual(c["steps"] + prefix, stat.engine_steps)

    def test_fixed_simulation_schedule_matches_original_root_policy_and_values(self):
        obs = Game(41).observe(0)
        for timed, old in [(TimedFlatRolloutAgent, BudgetedFlatRolloutAgent),
                           (TimedInformationSetMCTSAgent, InformationSetMCTSAgent)]:
            a = timed(seconds=.1, horizon=1, seed=93)
            b = old(budget=19, horizon=1, seed=93)
            with patch.object(a, "continue_sampling", side_effect=lambda: a.last_stats.simulations < 19):
                chosen = a.choose_action(obs)
            self.assertEqual(chosen, b.choose_action(obs))
            self.assertEqual(a.last_scores, b.last_scores)
            self.assertEqual(a.last_stats.engine_steps, 19)

    def test_hidden_true_hands_never_affect_fixed_schedule_and_input_is_unchanged(self):
        game = Game(41)
        changed = game.clone()
        changed.players[1]["hand"][0], changed.deck[0] = changed.deck[0], changed.players[1]["hand"][0]
        obs = game.observe(0)
        before = deepcopy(obs)
        self.assertEqual(obs, changed.observe(0))
        for cls in CLASSES:
            a, b = [cls(seconds=.1, horizon=8, seed=53) for _ in range(2)]
            with patch.object(a, "continue_sampling", side_effect=lambda: a.last_stats.simulations < 5), \
                 patch.object(b, "continue_sampling", side_effect=lambda: b.last_stats.simulations < 5):
                self.assertEqual(a.choose_action(obs), b.choose_action(changed.observe(0)))
            self.assertEqual(a.last_scores, b.last_scores)
        self.assertEqual(obs, before)

    def test_forced_actions_do_not_sample_or_wait(self):
        obs = Game(41).observe(0)
        obs["legal_actions"] = obs["legal_actions"][:1]
        for cls in CLASSES:
            a = cls(seconds=100., horizon=8)
            with patch("sgs2v2.agents.rollout.timed.PosteriorWorlds", side_effect=AssertionError("sampled")):
                self.assertEqual(a.choose_action(obs), obs["legal_actions"][0])
            self.assertEqual(a.last_stats.simulations, 0)
            self.assertEqual(a.last_stats.engine_steps, 0)


if __name__ == "__main__":
    unittest.main()
