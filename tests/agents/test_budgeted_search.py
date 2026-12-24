"""Semantics of completed-iteration search and explicit fallback."""
from copy import deepcopy
import unittest
from unittest.mock import patch
from sgs2v2.engine import Game
from sgs2v2.agents.probability.agent import HeuristicAgent
from sgs2v2.agents.search.agent import BeliefSearchAgent
from sgs2v2.agents.search.budgeted import BudgetedBeliefSearchAgent,SearchBudgetExceeded


class BudgetedSearchTests(unittest.TestCase):
    def test_invalid_budget(self):
        for x in (0,-1,float('nan'),float('inf')):
            with self.assertRaises(ValueError):BudgetedBeliefSearchAgent(seconds=x)

    def test_generous_budget_matches_exact_fixed_depth(self):
        game=Game(41);before=game.full_state();obs=game.observe(game.current)
        base=BeliefSearchAgent(depth=2,samples=2,seed=9)
        timed=BudgetedBeliefSearchAgent(seconds=30,max_depth=2,samples=2,seed=9)
        self.assertEqual(base.choose_action(obs),timed.choose_action(obs))
        self.assertEqual(base.last_scores,timed.last_scores)
        self.assertEqual(timed.completed_depth,2);self.assertFalse(timed.used_fallback)
        self.assertEqual(game.full_state(),before)

    def test_timeout_before_depth_one_uses_reported_fixed_fallback(self):
        obs=Game(41).observe(0);agent=BudgetedBeliefSearchAgent()
        with patch.object(agent,'_check_deadline',side_effect=SearchBudgetExceeded):
            self.assertEqual(agent.choose_action(obs),HeuristicAgent().choose_action(obs))
        self.assertTrue(agent.used_fallback);self.assertTrue(agent.budget_exceeded)
        self.assertEqual(agent.completed_depth,0);self.assertEqual(agent.last_scores,[])

    def test_incomplete_depth_does_not_replace_last_complete_root_comparison(self):
        obs=Game(41).observe(0);agent=BudgetedBeliefSearchAgent(seconds=30,max_depth=3,samples=2,seed=9)
        recurse=agent._minimax
        def interrupt(sim,remaining,*args):
            if remaining>0:raise SearchBudgetExceeded()
            return recurse(sim,remaining,*args)
        base=BeliefSearchAgent(depth=1,samples=2,seed=9)
        with patch.object(agent,'_minimax',side_effect=interrupt):action=agent.choose_action(obs)
        self.assertEqual(action,base.choose_action(obs));self.assertEqual(agent.last_scores,base.last_scores)
        self.assertEqual(agent.completed_depth,1);self.assertFalse(agent.used_fallback)
        self.assertTrue(agent.budget_exceeded)


if __name__=='__main__':unittest.main()
