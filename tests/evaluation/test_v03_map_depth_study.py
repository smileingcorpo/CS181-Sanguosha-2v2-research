import unittest

from experiments.evaluation.v03_map_depth_study import paired_difference, play


class MapDepthStudyTest(unittest.TestCase):
    @staticmethod
    def rows(*pairs):
        return [dict(seed=seed, candidate_team=side, result=result) for seed, results in enumerate(pairs)
                for side, result in enumerate(results)]

    def test_same_deal_and_swapped_sides_keep_difference_paired(self):
        ref = self.rows(('loss','win'),('loss','loss'))
        new = self.rows(('win','win'),('loss','win'))
        result = paired_difference(ref,list(reversed(new)))
        self.assertEqual(result['pairs'],2)
        self.assertEqual(result['difference_pp'],50.)
        self.assertEqual(result['paired_95_ci_pp'],[50.,50.])

    def test_rejects_incomplete_or_duplicate_sides(self):
        rows = self.rows(('win','loss'))
        with self.assertRaises(ValueError):
            paired_difference(rows,rows[:1])
        with self.assertRaises(ValueError):
            paired_difference(rows,rows + rows[:1])
        with self.assertRaises(ValueError):
            paired_difference(rows,[{**r,'seed':19} for r in rows])

    def test_repaired_game_smoke(self):
        row = play(dict(depth=2,opponent='fixed',seed=869400000,team=1))
        self.assertEqual((row['group'],row['seed'],row['candidate_team']),('map_minimax_d2_vs_fixed',869400000,1))
        self.assertIn(row['result'],('win','loss','draw'))
        self.assertGreater(row['candidate_decisions'],0)
        self.assertGreater(row['candidate_search_edges'],0)


if __name__ == '__main__':
    unittest.main()
