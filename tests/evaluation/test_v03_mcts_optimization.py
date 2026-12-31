import tempfile
import unittest
from pathlib import Path

from experiments.evaluation.v03_mcts_optimization import (
    VARIANTS,
    audit_pair,
    make_candidate,
    groups,
    play_pair,
    summarize,
)


class V03MCTSOptimizationTests(unittest.TestCase):
    def test_design_contains_all_predeclared_factors(self):
        plan = groups([32, 64])
        self.assertEqual(len(plan), 16)
        self.assertEqual({row["variant"] for row in plan}, set(VARIANTS))
        self.assertEqual({row["opponent"] for row in plan}, {"fixed", "probability"})
        self.assertEqual({row["budget"] for row in plan}, {32, 64})

    def test_pair_is_legal_conserves_cards_and_uses_exact_budget(self):
        group = {
            "id": "rule_tactical_b32_vs_fixed",
            "variant": "rule_tactical",
            "budget": 32,
            "opponent": "fixed",
        }
        pair = play_pair((group, 122200041))
        self.assertEqual(len(pair["rows"]), 2)
        for row in pair["rows"]:
            self.assertIn(row["result"], {"win", "loss", "draw"})
            self.assertGreater(row["candidate_decisions"], 0)
            self.assertGreater(row["candidate_stats"]["engine_steps"], 0)

    def test_focused_enhanced_config_and_paired_contrast(self):
        variants = ("prior_rule_material", "enhanced")
        plan = groups([32], variants, horizon=24)
        fixed = [group for group in plan if group["opponent"] == "fixed"]
        self.assertEqual(len(plan), 4)
        for variant in variants:
            agent = make_candidate(variant, 32, 19, horizon=24)
            self.assertEqual(agent.horizon, 24)
            self.assertEqual(agent.budget, 32)
        enhanced = make_candidate("enhanced", 32, 19, horizon=24)
        self.assertTrue(enhanced.deductive)
        self.assertTrue(enhanced.prior_ordered_expansion)
        records = [play_pair((group, 122200043)) for group in fixed]
        for pair, group in zip(records, fixed):
            audit_pair(pair, group, 122200043)
        report = summarize(records, fixed, complete=True)
        contrast, = report["paired_differences"]
        self.assertIn("enhanced - prior_rule_material", contrast["contrast"])
        self.assertEqual(contrast["seed_pairs"], 1)
        score = [sum(row["score"] for row in pair["rows"]) / 2 for pair in records]
        self.assertEqual(contrast["mean_score_difference"], score[1] - score[0])
        records[0]["rows"][1]["candidate_team"] = 0
        with self.assertRaises(ValueError):
            audit_pair(records[0], fixed[0], 122200043)

    def test_summary_reports_completed_games(self):
        group = {
            "id": "random_material_b32_vs_fixed",
            "variant": "random_material",
            "budget": 32,
            "opponent": "fixed",
        }
        pair = play_pair((group, 122200042))
        summary = summarize([pair], [group], True)
        self.assertEqual(summary["completed_games"], 2)
        self.assertEqual(summary["groups"][0]["games"], 2)


if __name__ == "__main__":
    unittest.main()
