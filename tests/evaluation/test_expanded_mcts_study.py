import unittest
from collections import Counter
from copy import deepcopy
from experiments.evaluation.expanded_mcts_study import design,play_pair,policy_seed,summarize,make_agent
from experiments.evaluation.expanded_baselines import audit_pair

class ExpandedMCTSStudyTests(unittest.TestCase):
    def test_design_does_not_select_one_favorable_training_seed(self):
        models=[f'mappo_{m}_seed{s}' for m in ('centralized','local') for s in (11,22,33)]
        plan=design([256,1024,4096],['fixed','probability'],models)
        self.assertEqual(len(plan),21)
        self.assertEqual(sum(g['purpose']=='common_opponent' for g in plan),12)
        self.assertEqual(sum(g['purpose']=='direct' for g in plan),3)
        self.assertEqual({g['b'] for g in plan if g['purpose']=='mappo_final'},set(models))
        self.assertEqual(len({g['id'] for g in plan}),21)

    def test_tree_and_flat_share_rng_family_but_seats_are_separate(self):
        self.assertEqual(policy_seed(50,0,'flat'),policy_seed(50,0,'ismcts'))
        self.assertNotEqual(policy_seed(50,0,'ismcts'),policy_seed(50,1,'ismcts'))

    def test_pair_reproducibility_conservation_and_work_accounting(self):
        group=dict(id='ismcts_vs_flat_b32',a='ismcts',b='flat',budget=32,purpose='direct',pairs=1)
        config=dict(ruleset='v0.2',pairs=1,seed=75280000,horizon=8,decision_cap=10000,opponents=[])
        first=play_pair((group,75280000,config));second=play_pair((group,75280000,config))
        audit_pair(first,group,75280000,config)
        self.assertEqual([r['trajectory_sha256'] for r in first['rows']],[r['trajectory_sha256'] for r in second['rows']])
        for row in first['rows']:
            for method in ('ismcts','flat'):
                counts=row['simulations'][method]
                self.assertEqual(counts['simulations'],counts['terminal_simulations']+counts['truncated_simulations'])
                self.assertLessEqual(counts['engine_steps'],row['timing'][method]['decisions']*32)
        result=summarize([first],config,[group],True)
        self.assertEqual(result['target_games'],2)
        self.assertEqual(result['completed_games'],2)
        self.assertTrue(result['complete'])

    def test_equal_budget_horizon_and_leaf(self):
        c=dict(horizon=128)
        a=make_agent('ismcts',1,c,1024);b=make_agent('flat',1,c,1024)
        self.assertEqual((a.budget,a.horizon,a.evaluator),(b.budget,b.horizon,b.evaluator))
        self.assertEqual(a.evaluator,'material')

if __name__=='__main__':unittest.main()