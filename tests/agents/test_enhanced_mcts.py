"""Tests for EnhancedInformationSetMCTSAgent, fast clone, and judgment evaluator."""
from copy import deepcopy
import unittest

from sgs2v2.engine import Game
from sgs2v2.agents.mcts.enhanced import (
    EnhancedInformationSetMCTSAgent,
    TimedEnhancedISMCTSAgent,
)
from sgs2v2.agents.search.agent import evaluate_state


class EnhancedMCTSTests(unittest.TestCase):
    def test_fast_clone_matches_deepcopy_across_rulesets(self):
        for ruleset in ("v0.1", "v0.2", "v0.3"):
            g = Game(27, ruleset=ruleset)
            for _ in range(8):
                if g.terminal:
                    break
                g.step(g.policy_rng.choice(g.legal_actions()))
            fast = g.clone()
            deep = deepcopy(g)
            self.assertEqual(fast.full_state(), deep.full_state())
            self.assertEqual(fast.log, deep.log)
            self.assertEqual(fast.rng.getstate(), deep.rng.getstate())
            self.assertEqual(fast.policy_rng.getstate(), deep.policy_rng.getstate())
            # Ensure independent execution after clone.
            if not fast.terminal:
                action = fast.legal_actions()[0]
                fast.step(action)
                deep.step(action)
                self.assertEqual(fast.full_state(), deep.full_state())

    def test_material_judgment_evaluator_is_antisymmetric_and_penalizes_debuffs(self):
        g = Game(19, ruleset="v0.3")
        base = evaluate_state(g, 0, "material_judgment")
        self.assertAlmostEqual(base, -evaluate_state(g, 1, "material_judgment"))
        indulgence = next(c for c in g.deck if c.kind == "indulgence")
        g.deck.remove(indulgence)
        g.players[1]["judgment_area"].append(indulgence)
        after = evaluate_state(g, 0, "material_judgment")
        self.assertGreater(after, base)
        self.assertAlmostEqual(after, -evaluate_state(g, 1, "material_judgment"))

    def test_enhanced_ismcts_is_legal_repeatable_and_observation_safe(self):
        g = Game(41, ruleset="v0.3")
        viewer = g.current
        other = (viewer + 1) % 4
        changed = g.clone()
        changed.players[other]["hand"][0], changed.deck[0] = changed.deck[0], changed.players[other]["hand"][0]
        self.assertEqual(g.observe(viewer), changed.observe(viewer))

        a = EnhancedInformationSetMCTSAgent(budget=128, horizon=16, seed=11)
        b = EnhancedInformationSetMCTSAgent(budget=128, horizon=16, seed=11)
        act_a = a.choose_action(g.observe(viewer))
        act_b = b.choose_action(changed.observe(viewer))
        self.assertIn(act_a, g.legal_actions())
        self.assertEqual(act_a, act_b)
        self.assertEqual(a.last_scores, b.last_scores)
        self.assertEqual(a.last_stats.engine_steps, 128)
        self.assertEqual(a.diagnostics()["continuation"]["policy"], "fixed_rule_fast")

    def test_timed_enhanced_ismcts_runs_cleanly_in_v03(self):
        g = Game(42, ruleset="v0.3")
        obs = g.observe(g.current)
        agent = TimedEnhancedISMCTSAgent(seconds=0.05, horizon=32, seed=5)
        action = agent.choose_action(obs)
        self.assertIn(action, obs["legal_actions"])
        self.assertGreaterEqual(agent.last_stats.simulations, 1)


if __name__ == "__main__":
    unittest.main()
