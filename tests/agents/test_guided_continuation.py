"""Information safety, fixed policy and exact-budget guided-rollout contracts."""
from copy import deepcopy
import random
import unittest
from unittest.mock import patch

from sgs2v2.engine import Game
from sgs2v2.agents.probability.agent import HeuristicAgent
from sgs2v2.agents.rollout.guided import RuleGuidedFlatRolloutAgent
from sgs2v2.agents.mcts.guided import RuleGuidedInformationSetMCTSAgent

CLASSES = (RuleGuidedFlatRolloutAgent, RuleGuidedInformationSetMCTSAgent)


class GuidedContinuationTests(unittest.TestCase):
    def test_legal_reproducible_exact_budget_and_root_visit_accounting(self):
        game = Game(41)
        obs = game.observe(game.current)
        original = deepcopy(obs)
        for cls in CLASSES:
            a, b = [cls(budget=256, horizon=16, seed=77) for _ in range(2)]
            action = a.choose_action(obs)
            self.assertIn(action, obs["legal_actions"])
            self.assertEqual(action, b.choose_action(obs))
            self.assertEqual(a.last_scores, b.last_scores)
            self.assertEqual(a.last_stats.engine_steps, 256)
            self.assertEqual(sum(r["visits"] for r in a.last_scores), a.last_stats.simulations)
            self.assertEqual(a.last_stats.simulations, a.last_stats.terminal_simulations + a.last_stats.truncated_simulations)
            c = a.last_continuation_counts
            self.assertEqual(c["steps"], c["rule_choices"] + c["forced"])
            prefix = a.last_stats.simulations if cls is RuleGuidedFlatRolloutAgent else a.last_stats.tree_selection_steps
            self.assertEqual(c["steps"] + prefix, 256)
            self.assertEqual(a.diagnostics()["continuation"]["policy"], "fixed_rule_state_only")
        self.assertEqual(obs, original)

    def test_same_observation_ignores_true_hidden_allocation(self):
        game = Game(41)
        viewer = game.current
        changed = game.clone()
        other = (viewer + 1) % 4
        changed.players[other]["hand"][0], changed.deck[0] = changed.deck[0], changed.players[other]["hand"][0]
        self.assertEqual(game.observe(viewer), changed.observe(viewer))
        for cls in CLASSES:
            a, b = [cls(budget=128, horizon=12, seed=91) for _ in range(2)]
            self.assertEqual(a.choose_action(game.observe(viewer)), b.choose_action(changed.observe(viewer)))
            self.assertEqual(a.last_scores, b.last_scores)

    def test_tail_sees_only_current_seat_observation_and_uses_unchanged_rule(self):
        game = Game(42)
        a = RuleGuidedFlatRolloutAgent(budget=64, horizon=16, seed=9)
        a.begin(game.observe(game.current))
        expected = HeuristicAgent(inference_mode="state_only")
        observed = []
        def choose(obs):
            self.assertEqual(obs["viewer"], game.current)
            for p in obs["players"]:
                if p["seat"] == obs["viewer"]:
                    self.assertEqual(p["hand"], game.players[p["seat"]]["hand"])
                else:
                    self.assertIsNone(p["hand"])
            observed.append(obs["viewer"])
            return expected.choose_action(obs)
        with patch.object(a.continuation_policy, "choose_action", side_effect=choose):
            depth = a.random_tail(game, 0, random.Random(3))
        self.assertTrue(observed)
        self.assertGreater(len(set(observed)), 1)
        self.assertEqual(a.last_stats.engine_steps, depth)
        self.assertEqual(a.continuation_policy.inference_mode, "state_only")
        self.assertEqual(game.log, [])

    def test_forced_real_action_uses_no_budget_or_rule_and_resets_diagnostics(self):
        for cls in CLASSES:
            game = Game(41)
            obs = game.observe(game.current)
            a = cls(budget=64, horizon=8, seed=9)
            a.choose_action(obs)
            obs["legal_actions"] = obs["legal_actions"][:1]
            with patch.object(a.continuation_policy, "choose_action", side_effect=AssertionError("forced")):
                self.assertEqual(a.choose_action(obs), obs["legal_actions"][0])
            self.assertEqual(a.last_stats.engine_steps, 0)
            self.assertEqual(a.last_continuation_counts, {"steps": 0, "rule_choices": 0, "forced": 0})

    def test_illegal_continuation_policy_is_rejected(self):
        game = Game(41)
        a = RuleGuidedFlatRolloutAgent(budget=64, horizon=8)
        a.begin(game.observe(game.current))
        with patch.object(a.continuation_policy, "choose_action", return_value={"type": "cheat"}):
            with self.assertRaisesRegex(RuntimeError, "illegal"):
                a.random_tail(game, 0, random.Random(0))

    def test_inherited_parameter_validation(self):
        for cls in CLASSES:
            for kwargs in ({"budget": 0}, {"horizon": 0}, {"seed": -1}, {"evaluator": "invalid"}):
                with self.assertRaises(ValueError):
                    cls(**kwargs)
        with self.assertRaises(ValueError):
            RuleGuidedInformationSetMCTSAgent(exploration=-1)


if __name__ == "__main__":
    unittest.main()
