"""Checks for benchmark scoring and paired-seed uncertainty reporting."""
import unittest

from experiments.evaluation.benchmark_belief_rollout import summarize


def row(seed, team, result):
    return {"seed": seed, "candidate_team": team, "result": result,
            "score": {"win": 1.0, "draw": 0.5, "loss": 0.0}[result],
            "turns": 20, "elapsed_seconds": 2.0,
            "candidate_decisions": 10, "candidate_seconds": 1.5}


class BenchmarkBeliefRolloutTests(unittest.TestCase):
    def test_draws_are_distinct_from_wins_and_have_half_score(self):
        result = summarize([row(1, 0, "win"), row(1, 1, "draw"),
                            row(2, 0, "loss"), row(2, 1, "draw")], 3)
        self.assertEqual((result["wins"], result["draws"], result["losses"]), (1, 2, 1))
        self.assertEqual(result["win_rate"], 0.25)
        self.assertEqual(result["score_rate"], 0.5)
        self.assertEqual(result["by_team"]["1"]["draws"], 2)
        self.assertAlmostEqual(result["seconds_per_candidate_decision"], 0.15)

    def test_bootstrap_preserves_team_assignment_pairs(self):
        # Each seed pair is exactly half a win: resampling pairs has no variation.
        result = summarize([row(1, 0, "win"), row(1, 1, "loss"),
                            row(2, 0, "loss"), row(2, 1, "win")], 5)
        self.assertEqual(result["paired_bootstrap_95_ci"]["win_rate"], [0.5, 0.5])

    def test_partial_output_does_not_report_complete_pair_interval(self):
        result = summarize([row(1, 0, "win"), row(1, 1, "loss"), row(2, 0, "win")], 5)
        self.assertIsNone(result["paired_bootstrap_95_ci"])
        self.assertEqual(result["complete_seed_pairs"], 1)


if __name__ == "__main__":
    unittest.main()
