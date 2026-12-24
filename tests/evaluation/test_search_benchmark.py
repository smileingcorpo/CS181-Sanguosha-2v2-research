"""Tests of experimental contrasts and profile isolation."""
import unittest

from experiments.search.benchmark_search_depth import make_profiles, paired_contrast, play_job


def row(profile, seed, team, score):
    return {"profile": profile, "seed": seed, "candidate_team": team, "score": score}


class SearchBenchmarkTests(unittest.TestCase):
    def test_depth_and_evaluator_sweeps_share_material_reference_once(self):
        profiles = make_profiles([1, 2, 3, 4, 5], 3, ["hp_only", "material", "tactical"])
        self.assertEqual(len(profiles), 8)
        self.assertEqual(len({p["id"] for p in profiles}), 8)
        depth_profiles = [p for p in profiles if p["evaluator"] == "material"]
        self.assertEqual({p["depth"] for p in depth_profiles}, {1, 2, 3, 4, 5})
        self.assertEqual({p["depth"] for p in profiles if p["evaluator"] in ("hp_only", "tactical")}, {3})

    def test_full_factorial_crosses_every_evaluator_with_every_depth(self):
        profiles = make_profiles([1, 2, 3], 2, ["hp_only", "material", "tactical"], True)
        candidates = [p for p in profiles if p["depth"]]
        self.assertEqual(len(candidates), 9)
        self.assertEqual({(p["depth"], p["evaluator"]) for p in candidates},
                         {(d, e) for d in [1, 2, 3]
                          for e in ["hp_only", "material", "tactical"]})

    def test_contrast_matches_seed_and_team_and_excludes_incomplete_pairs(self):
        rows = [row("a", 1, 0, 1), row("a", 1, 1, 1),
                row("b", 1, 0, 0), row("b", 1, 1, 1),
                row("a", 2, 0, 1), row("b", 2, 0, 0)]
        result = paired_contrast(rows, "a", "b", 11)
        self.assertEqual(result["paired_seeds"], 1)
        self.assertEqual(result["matched_games"], 2)
        self.assertEqual(result["score_rate_difference"], .5)
        self.assertIsNone(result["paired_seed_95_ci"])

    def test_degenerate_distribution_is_flagged_without_claiming_certainty(self):
        rows = [row(profile, seed, team, .5) for profile in ("a", "b")
                for seed in (1, 2) for team in (0, 1)]
        result = paired_contrast(rows, "a", "b", 11)
        self.assertEqual(result["paired_seed_95_ci"], [0., 0.])
        self.assertTrue(result["degenerate_observed_block_distribution"])


if __name__ == "__main__":
    unittest.main()
