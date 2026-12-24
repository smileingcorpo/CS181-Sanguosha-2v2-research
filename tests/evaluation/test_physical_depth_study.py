"""Checks for physical-rule depth experiments and common-seed comparisons."""
from copy import deepcopy
import unittest
from unittest.mock import patch
from experiments.evaluation.expanded_search_study import design, depth_differences, run_pair


class PhysicalDepthStudyTests(unittest.TestCase):
    def test_design_changes_depth_only_within_opponent(self):
        plan = design([1, 2, 3, 4, 5], ['material'], ['fixed', 'probability'])
        self.assertEqual(len(plan), 10)
        self.assertEqual(len({g['id'] for g in plan}), 10)
        for opponent in ('fixed', 'probability'):
            self.assertEqual([g['depth'] for g in plan if g['b'] == opponent], [1, 2, 3, 4, 5])
        self.assertTrue(all(g['a'] == 'search' and g['evaluator'] == 'material' for g in plan))

    def test_worker_preserves_physical_rules_and_sampling(self):
        group = design([5], ['material'], ['fixed'])[0]
        config = dict(ruleset='v0.3', samples=1, decision_cap=10000)
        original = deepcopy(config)
        with patch('experiments.evaluation.expanded_search_study.base.play_pair', return_value='ok') as worker:
            self.assertEqual(run_pair((group, 19, config)), 'ok')
        forwarded = worker.call_args.args[0]
        self.assertEqual(forwarded[2], {**config, 'depth': 5, 'evaluator': 'material'})
        self.assertEqual(config, original)

    def test_depth_difference_uses_only_shared_swapped_pairs(self):
        plan = design([1, 2], ['material'], ['fixed'])
        def record(group, seed, outcomes):
            return dict(group=group['id'], seed=seed, rows=[dict(result=x) for x in outcomes])
        records = [record(plan[0], 10, ['loss', 'loss']),
                   record(plan[1], 10, ['win', 'loss']),
                   record(plan[0], 11, ['win', 'win']),
                   record(plan[1], 12, ['loss', 'loss'])]
        result = depth_differences(records, plan)
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0]['seed_pairs'], 1)
        self.assertEqual(result[0]['mean_win_rate_difference'], .5)
        self.assertEqual(result[0]['paired_bootstrap95'], [.5, .5])
        self.assertEqual(result[0]['reference_depth'], 1)
        self.assertEqual(result[0]['depth'], 2)

    def test_no_difference_from_nonoverlapping_games(self):
        plan = design([1, 2], ['material'], ['fixed'])
        self.assertEqual(depth_differences([], plan), [])


if __name__ == '__main__':
    unittest.main()