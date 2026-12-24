import unittest
from experiments.evaluation.v03_multiseed_benchmark import summarize_clustered


def pair(seed, first, second):
    return {'seed':seed,'rows':[{'seed':seed,'candidate_team':team,'result':result}
                               for team,result in enumerate((first,second))]}


class MultiSeedBenchmarkTests(unittest.TestCase):
    def test_clustered_summary_keeps_training_seed_as_unit(self):
        data = {101: [pair(s, 'win', 'win') for s in (3,4)],
                202: [pair(s, 'loss', 'loss') for s in (3,4)]}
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
        data = {1: [pair(3, 'win', 'draw')], 2: [pair(3, 'loss', 'loss')]}
        summary = summarize_clustered(data, bootstrap_seed=8, reps=2000)
        self.assertEqual(summary["mean_training_seed_win_rate"], 0.25)
        self.assertEqual(summary["pooled_win_rate"], 0.25)

    def test_common_game_randomness_does_not_disappear_with_more_models(self):
        pairs = [pair(3, 'win', 'win'), pair(4, 'loss', 'loss')]
        summary = summarize_clustered({i: pairs for i in range(5)}, reps=2000)
        self.assertEqual(summary["crossed_bootstrap_95_ci"], [0., 1.])

    def test_rejects_mismatched_evaluation_seeds(self):
        with self.assertRaisesRegex(ValueError, "ordered evaluation"):
            summarize_clustered({1: [pair(4, 'win', 'win')], 2: [pair(5, 'win', 'win')]}, reps=2000)

    def test_rejects_duplicate_assignment_before_crossed_bootstrap(self):
        record = pair(4, 'win', 'win')
        record['rows'][1]['candidate_team'] = 0
        with self.assertRaisesRegex(ValueError, 'Duplicate candidate team'):
            summarize_clustered({1: [record]}, reps=2000)


if __name__ == "__main__":
    unittest.main()

