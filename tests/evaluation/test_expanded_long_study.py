import unittest
from unittest.mock import patch
from experiments.evaluation import expanded_baselines as base
from experiments.evaluation.expanded_search_study import design
from experiments.maintenance.run_expanded_long_tasks import training_command

class ExpandedLongStudyTests(unittest.TestCase):
    def test_factorial_has_twenty_four_independent_groups(self):
        plan=design([1,2,3,4],['hp_only','material','tactical'],['fixed','probability'])
        self.assertEqual(len(plan),24)
        self.assertEqual(len({g['id'] for g in plan}),24)
        self.assertTrue(all(g['a']=='search' for g in plan))

    def test_evaluator_is_forwarded_and_default_stays_material(self):
        with patch.object(base,'BeliefSearchAgent') as agent:
            base.make_agent('search',7,dict(depth=3,samples=2,evaluator='hp_only'))
            self.assertEqual(agent.call_args.kwargs['evaluator'],'hp_only')
            base.make_agent('search',7,dict(depth=2,samples=2))
            self.assertEqual(agent.call_args.kwargs['evaluator'],'material')

    def test_custom_summary_uses_experiment_plan(self):
        plan=design([1,2],['material'],['fixed'])
        summary=base.summarize([],dict(pairs=100,ruleset='v0.2'),False,plan)
        self.assertEqual(summary['target_games'],400)

    def test_training_always_explicitly_uses_expanded_rules(self):
        cmd=training_command('unused',2000000,11,'centralized')
        self.assertEqual(cmd[cmd.index('--ruleset')+1],'v0.2')
        self.assertEqual(cmd[cmd.index('--opponent')+1],'balanced')
        self.assertNotIn('--resume',cmd)
        self.assertIn('--resume',training_command('unused',2000000,11,'local',True))

if __name__=='__main__':unittest.main()