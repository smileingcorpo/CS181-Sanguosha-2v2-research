import unittest

import numpy as np

from experiments.training import run_v03_mappo_fixed_combinations as run
from experiments.training import run_v03_mappo_fixed_wide as wide


class CombinationProtocolTest(unittest.TestCase):
    def test_reused_runs_match_wide_settings(self):
        for name, alias in run.REUSE.items():
            for seed in run.STAGES['sweep']['seeds']:
                self.assertEqual(run.settings('sweep', name, seed), wide.settings('sweep', alias, seed))

    def test_confirmation_uses_new_training_and_deal_seeds(self):
        stages = [run.STAGES['preflight'], run.STAGES['confirm'], *wide.STAGES.values()]
        train, decks = set(), set()
        for spec in stages:
            seed_set = set(spec['seeds'])
            self.assertFalse(train & seed_set)
            train |= seed_set
            for start, pairs in ((spec['validation_seed'], spec['eval_pairs']), (spec['test_seed'], spec['final_pairs'])):
                block = set(range(start,start+pairs))
                self.assertFalse(decks & block)
                decks |= block

    def test_selection_is_limited_to_combinations_and_uses_primary_policy(self):
        records = {n:[{'models':{'validation_selected':{'wins': 0 if n in run.CANDIDATES else 20},
                                'terminal':{'wins':99 if n == 'c111' else 0}}}] for n in run.DESIGN}
        self.assertEqual(run.select_challenger(records), 'c011')
        records['c101'][0]['models']['validation_selected']['wins'] = 1
        self.assertEqual(run.select_challenger(records), 'c101')

    def test_effects_distinguish_additive_and_interaction_gain(self):
        a,b,c = tuple(run.FACTORS)
        values = {n:{'terminal':{'win_rate':.5+.02*bits[a]+.06*(2*bits[b]-1)*(2*bits[c]-1)}}
                  for n,bits in run.DESIGN.items()}
        effects = run.factorial_effects(values,'terminal')
        self.assertAlmostEqual(effects[a],2.)
        self.assertAlmostEqual(effects[b],0.)
        self.assertAlmostEqual(effects[b+'*'+c],12.)
        self.assertAlmostEqual(effects[a+'*'+b+'*'+c],0.)

    def test_paired_comparison_keeps_selected_and_terminal_separate(self):
        lose,wins = np.zeros((2,2),dtype=bool),np.ones((2,2),dtype=bool)
        reports = {}
        for name, selected in ((run.BASE,lose),(run.SINGLE,wins)):
            matrices = {'validation_selected':selected,'terminal':lose}
            reports[name] = [(matrices,dict(models={k:dict(wins=int(v.sum()),draws=0,losses=int((~v).sum()))
                                                    for k,v in matrices.items()}))]
        outcome = run.outcomes(reports,run.SINGLE)[run.BASE]
        self.assertEqual(outcome['validation_selected']['difference_pp'],-100.)
        self.assertEqual(outcome['terminal']['difference_pp'],0.)


if __name__ == '__main__':
    unittest.main()
