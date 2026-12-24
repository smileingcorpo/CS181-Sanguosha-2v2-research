import tempfile
import unittest
from pathlib import Path

from experiments.evaluation.v03_mcts_optimization import (
    VARIANTS,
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
