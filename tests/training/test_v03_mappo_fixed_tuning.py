"""Checks for the fixed-opponent MAPPO tuning protocol."""
import unittest

import numpy as np

from experiments.training.run_v03_mappo_fixed_tuning import (
    STAGES, VARIANTS, challenger, paired_difference, result_rows, settings,
)


class FixedTuningTests(unittest.TestCase):
    def test_only_one_hyperparameter_changes(self):
        baseline = settings('screen', 'baseline', 11)
        for variant, differences in VARIANTS.items():
            trial = settings('screen', variant, 11)
            self.assertEqual({k:v for k,v in trial.items() if k not in baseline or v != baseline[k]},
                             differences)
            self.assertEqual(trial['validation_opponents'], ['fixed'])
            self.assertEqual(trial['final_opponents'], ['fixed'])
        ranges = []
        for stage in STAGES.values():
            ranges.extend([set(range(stage['validation_seed'],stage['validation_seed']+stage['eval_pairs'])),
                           set(range(stage['test_seed'],stage['test_seed']+stage['final_pairs']))])
        self.assertEqual(len(set.union(*ranges)),sum(map(len,ranges)))
        self.assertFalse(set(STAGES['screen']['seeds']) & set(STAGES['confirm']['seeds']))

    def test_selects_challenger_only_deterministically(self):
        screen = {v:{'wins':0} for v in VARIANTS}
        screen['baseline']['wins'] = 100
        self.assertEqual(challenger(screen),'lower_lr')
        screen['entropy_decay']['wins'] = 1
        self.assertEqual(challenger(screen),'entropy_decay')

    def test_duplicate_team_rejected(self):
        rows = [dict(seed=80,candidate_team=t,result='win',score=1) for t in (0,1)]
        payload = dict(split='test',selection_split='validation_only',results=[dict(
            ruleset='v0.3',opponent='fixed',deterministic=True,games=2,wins=2,draws=0,losses=0,rows=rows)])
        self.assertEqual(len(result_rows(payload,80,1)),2)
        rows[1]['candidate_team'] = 0
        with self.assertRaisesRegex(ValueError,'duplicate'):
            result_rows(payload,80,1)

    def test_paired_difference_reuses_matched_dimensions(self):
        baseline = np.zeros((3,4,2),dtype=bool)
        tuned = baseline.copy()
        tuned[:,:,0] = True
        report = paired_difference(baseline,tuned,reps=50)
        self.assertEqual(report['difference_pp'],50)
        self.assertEqual(report['paired_95_ci_pp'],[50,50])
        with self.assertRaises(ValueError):
            paired_difference(baseline,tuned[:2])


if __name__ == '__main__':
    unittest.main()
