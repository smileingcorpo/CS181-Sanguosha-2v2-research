from copy import deepcopy
import unittest
import numpy as np
from sgs2v2.engine import Game
from sgs2v2.agents.mappo.features import codec_for_ruleset
from sgs2v2.agents.mappo.networks import Actor,Critic
from sgs2v2.agents.paper_vdma.networks import RecurrentActor,make_critic
from sgs2v2.agents.probability.belief_fixed import BeliefGuidedFixedRuleAgent
from sgs2v2.agents.baselines.fixed import FixedRuleAgent
from experiments.training.rollouts import Collector
from experiments.training.paper_vdma.collector import Collector as VDMACollector
from tests.engine.test_physical_cards import setup_game

class V03LearningTests(unittest.TestCase):
    def test_observation_and_actions_are_versioned_and_hidden_safe(self):
        game=Game(431,ruleset='v0.3');obs=game.observe(game.current);codec=codec_for_ruleset('v0.3')
        features=codec.encode_observation(obs)
        self.assertEqual(features.shape,(codec.OBS_DIM,))
        self.assertEqual(codec.encode_actions(obs).shape,(len(obs['legal_actions']),codec.ACTION_DIM))
        changed=deepcopy(obs)
        for player in changed['players']:
            if player['seat']!=obs['viewer']:player['hand']=['peach']*player['hand_count']
        np.testing.assert_array_equal(features,codec.encode_observation(changed))
        self.assertEqual(codec.encode_critic(game,obs,'local').shape,(codec.CRITIC_DIM,))
        self.assertEqual(codec.encode_critic(game,obs,'centralized').shape,(codec.CRITIC_DIM,))
        local=codec.encode_critic(game,obs,'local');central=codec.encode_critic(game,obs,'centralized')
        self.assertEqual(float(local[codec.OBS_DIM:].sum()),0.)
        self.assertGreater(float(central[codec.OBS_DIM:].sum()),0.)
        a=codec.encode_action({'type':'equip','slot':'weapon'})
        b=codec.encode_action({'type':'equip','slot':'defensive_horse'})
        self.assertFalse(np.array_equal(a,b))
    def test_random_v03_game_encodes_every_legal_action(self):
        game=Game(891,ruleset='v0.3');codec=codec_for_ruleset('v0.3');seen=set()
        while not game.terminal:
            obs=game.observe(game.current);codec.encode_observation(obs);codec.encode_actions(obs)
            seen.update(a['type'] for a in obs['legal_actions'])
            game.step(game.policy_rng.choice(obs['legal_actions']))
        self.assertTrue({'use_indulgence','use_supply_shortage','use_lightning'} <= seen)
    def test_both_learners_collect_and_update_v03(self):
        import torch
        from argparse import Namespace
        from experiments.training.train_mappo import ppo_update
        from experiments.training.paper_vdma.train import update
        torch.set_num_threads(1)
        actor,critic=Actor(16,3),Critic(16,3)
        data=Collector(19,2,'centralized','fixed','v0.3').collect(actor,critic,8)
        args=Namespace(gamma=1.,gae_lambda=.95,epochs=1,minibatch=8,clip=.2,entropy=.01,target_kl=.03)
        metrics=ppo_update(actor,critic,torch.optim.Adam(actor.parameters()),torch.optim.Adam(critic.parameters()),data,args,'cpu')
        self.assertTrue(all(np.isfinite(v) for v in metrics.values()))
        actor=RecurrentActor(16,3);critic=make_critic('vdma_core',16,8,3)
        collector=VDMACollector(23,2,16,'v0.3',1,'terminal','fixed')
        target=deepcopy(critic).requires_grad_(False);batch=collector.collect(actor,critic,target,8,.99)
        metrics=update(actor,critic,torch.optim.Adam(actor.parameters()),torch.optim.Adam(critic.parameters()),batch)
        self.assertTrue(all(np.isfinite(v) for v in metrics.values()))

    def test_belief_fixed_policy_is_identical_on_nontactical_nodes(self):
        game=Game(822,ruleset='v0.3');obs=game.observe(game.current)
        fixed=FixedRuleAgent().choose_action(obs)
        guided=BeliefGuidedFixedRuleAgent(samples=4,seed=8).choose_action(obs)
        if fixed['type'] not in {'use_kill','use_duel','use_savage_assault','use_archery_attack','use_indulgence','use_supply_shortage','use_lightning'}:
            self.assertEqual(fixed,guided)
    def test_belief_fixed_uses_joint_posterior_on_delayed_tactic(self):
        game=setup_game({0:['indulgence']});obs=game.observe(0)
        agent=BeliefGuidedFixedRuleAgent(samples=8,seed=13)
        action=agent.choose_action(obs)
        self.assertIn(action,obs['legal_actions'])
        self.assertIsNotNone(agent.last_beliefs)
