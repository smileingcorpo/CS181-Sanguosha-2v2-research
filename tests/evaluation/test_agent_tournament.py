"""Tournament scheduling, information boundaries, model balance and scoring."""
from collections import Counter
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from experiments.evaluation.agent_tournament import (POLICIES, make_jobs, model_seed_pair,
    ObservationRolloutAgent, league_matrices, play, make_agent, seat_seed)
from sgs2v2.engine import Game
from sgs2v2.agents.rollout.agent import BeliefRolloutAgent


class AgentTournamentTests(unittest.TestCase):
    def test_complete_paired_schedule_balances_all_nine_trained_model_combinations(self):
        jobs=make_jobs(POLICIES,18,104200000,Path('models'))
        self.assertEqual(len(jobs),21*18*2)
        seen=Counter((j['a'],j['b'],j['seed'],j['candidate_team']) for j in jobs)
        self.assertTrue(all(n==1 for n in seen.values()))
        matchup=[j for j in jobs if j['a']=='mappo_global' and j['b']=='ppo_local']
        model_counts=Counter((j['a_training_seed'],j['b_training_seed']) for j in matchup)
        self.assertEqual(len(model_counts),9)
        self.assertEqual(set(model_counts.values()),{4})
        paired={}
        for j in matchup:paired.setdefault(j['seed'],[]).append(j)
        for pair in paired.values():
            self.assertEqual({j['candidate_team'] for j in pair},{0,1})
            self.assertEqual(len({(j['a_training_seed'],j['b_training_seed']) for j in pair}),1)

    def test_matrix_reverse_win_rate_accounts_for_draws(self):
        summary={'random vs belief_fixed':{'games':10,'wins':2,'losses':5,'draws':3}}
        wins,scores,games=league_matrices(['random','belief_fixed'],summary)
        self.assertEqual(wins[0,1],.2)
        self.assertEqual(wins[1,0],.5)
        self.assertEqual(scores[0,1],.35)
        self.assertEqual(scores[1,0],.65)
        self.assertEqual(games[0,1],10)

    def test_rollout_observation_proxy_preserves_visible_private_history(self):
        game=Game(41);obs=game.observe(game.current)
        other=(game.current+1)%4
        obs['log'].append({'kind':'stolen_hand','source':other,'target':game.current,
                           'card':game.players[other]['hand'][0]})
        before=deepcopy(obs)
        seen=[]
        def capture(policy,proxy):
            seen.append(proxy.observe(obs['viewer']))
            self.assertEqual(proxy.card_conservation(),game.card_conservation())
            return proxy.legal_actions()[0]
        with patch.object(BeliefRolloutAgent,'choose_action',capture):
            action=ObservationRolloutAgent(77,samples=1).choose_action(obs)
        self.assertEqual(obs,before)
        self.assertEqual(seen[0],obs)
        self.assertIn(action,obs['legal_actions'])

    def test_observation_adapter_matches_original_flat_rollout(self):
        game=Game(42);before=game.full_state()
        reference=BeliefRolloutAgent(samples=1,seed=123).choose_action(game)
        adapted=ObservationRolloutAgent(seed=123,samples=1).choose_action(game.observe(game.current))
        self.assertEqual(reference,adapted)
        self.assertEqual(game.full_state(),before)

    def test_match_is_reproducible_without_engine_rng_sharing_and_reports_both_costs(self):
        job={'a':'random','b':'belief_fixed','seed':104200099,'candidate_team':0,
             'models':'unused','a_training_seed':None,'b_training_seed':None}
        a,b=play(job),play(job)
        for key in ('result','score','turns','decisions','candidate_counts','opponent_counts'):
            self.assertEqual(a[key],b[key])
        self.assertEqual(a['candidate_decisions']+a['opponent_decisions'],a['decisions'])
        self.assertEqual(a['score'],{'win':1.,'loss':0.,'draw':.5}[a['result']])
        self.assertGreaterEqual(a['candidate_seconds'],0.)
        self.assertGreaterEqual(a['opponent_seconds'],0.)
        self.assertNotEqual(seat_seed(job['seed'],'random',0),seat_seed(job['seed'],'random',1))

    def test_non_model_game_does_not_import_torch(self):
        from builtins import __import__ as real_import

        def no_torch(name, *args, **kwargs):
            if name == 'torch' or name.startswith('torch.'):
                raise ModuleNotFoundError(name)
            return real_import(name, *args, **kwargs)

        job = {'a':'random', 'b':'belief_fixed', 'seed':31, 'candidate_team':0,
               'models':'unused', 'a_training_seed':None, 'b_training_seed':None}
        with patch('builtins.__import__', side_effect=no_torch):
            result = play(job)
        self.assertGreater(result['decisions'], 0)

    def test_prior_and_belief_share_exact_fixed_scoring_parameters(self):
        prior=make_agent('prior_fixed',1,Path('.'))
        belief=make_agent('belief_fixed',1,Path('.'))
        self.assertEqual(prior.params,belief.params)
        self.assertIsNone(prior.calibrator)
        self.assertIsNone(belief.calibrator)
        self.assertEqual(prior.inference_mode,'deck_prior')
        self.assertEqual(belief.inference_mode,'history_plus_state')


if __name__=='__main__':unittest.main()
