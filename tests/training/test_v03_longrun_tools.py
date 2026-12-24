import unittest
from experiments.evaluation.v03_multiseed_benchmark import summarize_clustered


class MultiSeedBenchmarkTests(unittest.TestCase):
    def test_clustered_summary_keeps_training_seed_as_unit(self):
        def pair(result):
            return {"rows": [{"result": result}, {"result": result}]}
        data = {
            101: [pair("win"), pair("win")],
            202: [pair("loss"), pair("loss")],
        }
        summary = summarize_clustered(data, bootstrap_seed=7, reps=2000)
        self.assertEqual(summary["n_training_seeds"], 2)
        self.assertEqual(summary["mean_training_seed_win_rate"], 0.5)
        self.assertEqual(summary["pooled_games"], 8)
        self.assertEqual(summary["pooled_wins"], 4)
        self.assertEqual(summary["pooled_win_rate"], 0.5)
        low, high = summary["crossed_bootstrap_95_ci"]
        self.assertEqual(low, 0.0)
        self.assertEqual(high, 1.0)

    def test_draws_are_not_counted_as_wins(self):
        data = {1: [{"rows": [{"result": "win"}, {"result": "draw"}]}],
                2: [{"rows": [{"result": "loss"}, {"result": "loss"}]}]}
        summary = summarize_clustered(data, bootstrap_seed=8, reps=2000)
        self.assertEqual(summary["mean_training_seed_win_rate"], 0.25)
        self.assertEqual(summary["pooled_win_rate"], 0.25)

    def test_common_game_randomness_does_not_disappear_with_more_models(self):
        pairs = [{"seed": 3, "rows": [{"result": "win"}]*2},
                 {"seed": 4, "rows": [{"result": "loss"}]*2}]
        summary = summarize_clustered({i: pairs for i in range(5)}, reps=2000)
        self.assertEqual(summary["crossed_bootstrap_95_ci"], [0., 1.])

    def test_rejects_mismatched_evaluation_seeds(self):
        def pair(seed):
            return {"seed": seed, "rows": [{"result": "win"}]*2}
        with self.assertRaisesRegex(ValueError, "ordered evaluation"):
            summarize_clustered({1: [pair(4)], 2: [pair(5)]}, reps=2000)


if __name__ == "__main__":
    unittest.main()

