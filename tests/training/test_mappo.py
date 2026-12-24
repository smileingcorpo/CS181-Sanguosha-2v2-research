"""Correctness tests for information boundaries, team events, PPO and checkpoints."""
from copy import deepcopy
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import numpy as np
import torch

from sgs2v2.engine import Game
from sgs2v2.agents.mappo.features import (encode_observation, encode_actions, encode_critic,
                                        OBS_DIM, ACTION_DIM, FEATURE_VERSION)
from sgs2v2.agents.mappo.networks import Actor, Critic, distribution
from sgs2v2.agents.mappo.agent import MAPPOAgent
from experiments.training.rollouts import Collector, gae, team_step
from experiments.training.train_mappo import main, ppo_update


class MAPPOTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_actor_observation_does_not_read_hidden_hands_or_deck_order(self):
        game=Game(41);obs=game.observe(game.current)
        local=encode_observation(obs);central=encode_critic(game,obs)
        game.players[1]['hand'][0],game.deck[0]=game.deck[0],game.players[1]['hand'][0]
        changed=game.observe(game.current)
        # Public counts remain the same even when a different actual hidden card is assigned.
        self.assertTrue(np.array_equal(local,encode_observation(changed)))
        poison=deepcopy(changed)
        for p in poison['players']:
            if p['seat'] != poison['viewer']:p['hand']=['peach']*100
        self.assertTrue(np.array_equal(local,encode_observation(poison)))
        game.players[1]['hand']=['peach']*len(game.players[1]['hand'])
        self.assertFalse(np.array_equal(central,encode_critic(game,changed)))
        self.assertTrue(np.array_equal(encode_critic(game,obs,'local')[:OBS_DIM],local))
        self.assertTrue(np.all(encode_critic(game,obs,'local')[OBS_DIM:] == 0))

    def test_action_codec_distinguishes_all_legal_choices_in_games(self):
        phases=set()
        for seed in (7,31,59):
            game=Game(seed)
            while not game.terminal:
                obs=game.observe(game.current);phases.add(obs['phase'])
                array=encode_actions(obs)
                self.assertEqual(array.shape[1],ACTION_DIM)
                self.assertEqual(len({row.tobytes() for row in array}),len(array))
                game.step(game.policy_rng.choice(obs['legal_actions']))
        self.assertIn('discard',phases)

    def test_ragged_mask_has_zero_probability_for_padding(self):
        actor=Actor(16);obs=Game(41).observe(0)
        actions=encode_actions(obs)
        d=distribution(actor,[encode_observation(obs)]*2,[actions,actions[:1]])
        self.assertTrue(torch.all(d.probs[1,1:] == 0))
        self.assertEqual(d.probs[1,0].item(),1.)

    def test_terminal_reward_bootstrap_and_chunk_bootstrap(self):
        rewards=np.array([[0.],[1.]],dtype=np.float32)
        done=np.array([[0.],[1.]],dtype=np.float32)
        values=np.array([[.2],[.3]],dtype=np.float32)
        adv,returns=gae(rewards,done,values,np.array([99.]),1.,1.)
        np.testing.assert_allclose(returns,[[1.],[1.]],atol=1e-6)
        _,returns=gae(np.array([[0.]],dtype=np.float32),np.array([[0.]],dtype=np.float32),
                      np.array([[.2]],dtype=np.float32),np.array([.8]),1.,1.)
        self.assertAlmostEqual(float(returns[0,0]),.8,places=6)

    def test_team_event_can_switch_teammates_and_assign_enemy_terminal(self):
        class FakeGame:
            def __init__(self,terminal_on_enemy=False):
                self.players=[{'team':0},{'team':1},{'team':1},{'team':0}]
                self.current=0;self.terminal=False;self.winner=None;self.terminal_on_enemy=terminal_on_enemy
            def step(self,a):
                if self.current==0:self.current=1
                elif self.terminal_on_enemy:self.terminal=True;self.winner=1
                else:self.current=3
            def observe(self,s):return {'legal_actions':[{}]}
        class Rival:
            def choose_action(self,o):return {}
        game=FakeGame();r,d=team_step(game,{},0,Rival())
        self.assertEqual((r,d,game.current),(0.,False,3))
        game=FakeGame(True);r,d=team_step(game,{},0,Rival())
        self.assertEqual((r,d),(0.,True))

    def test_shared_collector_returns_real_decisions_and_updates_parameters(self):
        actor,critic=Actor(16),Critic(16)
        collector=Collector(2,n_envs=2)
        rollout=collector.collect(actor,critic,4)
        from argparse import Namespace
        args=Namespace(gamma=1.,gae_lambda=.95,epochs=2,minibatch=4,clip=.2,entropy=.01,target_kl=.03)
        before=[p.detach().clone() for p in actor.parameters()]
        metrics=ppo_update(actor,critic,torch.optim.Adam(actor.parameters(),lr=1e-3),
                           torch.optim.Adam(critic.parameters(),lr=1e-3),rollout,args,'cpu')
        self.assertTrue(all(np.isfinite(v) for v in metrics.values()))
        self.assertTrue(any(not torch.equal(a,b) for a,b in zip(before,actor.parameters())))
        for game,team in zip(collector.games,collector.teams):
            self.assertEqual(game.players[game.current]['team'],team)
            self.assertEqual(sum(game.card_conservation().values()),64)

    def test_training_checkpoint_resume_matches_continuous_training_and_actor_only(self):
        with TemporaryDirectory(prefix='sgs2v2_mappo_test_') as temp:
            common=['train','--hidden','16','--n-envs','2','--horizon','4','--epochs','1',
                    '--minibatch','8','--eval-pairs','1','--final-pairs','1','--eval-every','100000']
            full=Path(temp)/'full';resumed=Path(temp)/'resumed'
            for out,steps,resume in ((full,'16',False),(resumed,'8',False),(resumed,'16',True)):
                argv=common+['--out',str(out),'--steps',steps]+(['--resume'] if resume else [])
                with patch.object(sys,'argv',argv):main()
            a=torch.load(full/'actor_latest.pt',weights_only=True)
            b=torch.load(resumed/'actor_latest.pt',weights_only=True)
            for name in a['actor']:self.assertTrue(torch.equal(a['actor'][name],b['actor'][name]),name)
            archived=torch.load(resumed/'actor_step_000000008.pt',weights_only=True)
            self.assertEqual(archived['steps'],8)
            self.assertTrue((resumed/'actor_step_000000016.pt').exists())
            self.assertTrue(any(not torch.equal(archived['actor'][key],b['actor'][key]) for key in b['actor']))
            agent=MAPPOAgent(full/'actor_latest.pt')
            obs=Game(19).observe(0)
            self.assertIn(agent.choose_action(obs),obs['legal_actions'])
            self.assertFalse(hasattr(agent,'critic'))
            self.assertEqual(json.loads((full/'status.json').read_text())['status'],'complete')


if __name__=='__main__':unittest.main()
