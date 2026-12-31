from copy import deepcopy
import random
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
    def test_public_target_context_is_aligned_and_ignores_hidden_cards(self):
        from sgs2v2.agents.mappo.features import ruleset_for_version
        base = codec_for_ruleset('v0.3')
        context = codec_for_ruleset('v0.3', 4)
        self.assertEqual(ruleset_for_version(4), 'v0.3')
        with self.assertRaises(ValueError):
            codec_for_ruleset('v0.2', 4)
        game = setup_game({0:['duel'],1:['kill'],2:['dodge']}, hp={1:1,2:3}, judgments={1:['indulgence']})
        obs = game.observe(0)
        encoded = context.encode_actions(obs)
        np.testing.assert_array_equal(encoded[:, :base.ACTION_DIM], base.encode_actions(obs))
        rows = {a['target']: encoded[i, base.ACTION_DIM:] for i,a in enumerate(obs['legal_actions']) if a['type']=='use_duel'}
        self.assertEqual(set(rows), {1,2})
        np.testing.assert_array_equal(rows[1][:6], [1.,0.,1.,.25,1./16,1./4])
        np.testing.assert_array_equal(rows[2][:6], [1.,0.,1.,.75,1./16,2./4])
        np.testing.assert_array_equal(rows[1][-3:], [1.,0.,0.])
        end = obs['legal_actions'].index({'type':'end_play'})
        self.assertFalse(encoded[end, base.ACTION_DIM:].any())
        game.players[1]['hand'], game.players[2]['hand'] = game.players[2]['hand'], game.players[1]['hand']
        np.testing.assert_array_equal(encoded, context.encode_actions(game.observe(0)))

    def test_target_actor_starts_with_same_policy_and_rng(self):
        import torch
        from sgs2v2.agents.mappo.networks import distribution, training_actor
        obs = setup_game({0:['duel']}).observe(0)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(19)
            actor = training_actor(16, 3)
            expected_rng = torch.get_rng_state()
            torch.manual_seed(19)
            variant = training_actor(16, 4)
            torch.testing.assert_close(torch.get_rng_state(), expected_rng)
        base, context = codec_for_ruleset('v0.3'), codec_for_ruleset('v0.3', 4)
        local = [base.encode_observation(obs)]
        a = distribution(actor, local, [base.encode_actions(obs)])
        b = distribution(variant, local, [context.encode_actions(obs)])
        torch.testing.assert_close(a.probs, b.probs)

    def test_random_v03_game_encodes_every_legal_action(self):
        game=Game(891,ruleset='v0.3');codec=codec_for_ruleset('v0.3');seen=set()
        while not game.terminal:
            obs=game.observe(game.current);codec.encode_observation(obs);codec.encode_actions(obs)
            seen.update(a['type'] for a in obs['legal_actions'])
            game.step(game.policy_rng.choice(obs['legal_actions']))
        self.assertTrue({'use_indulgence','use_supply_shortage','use_lightning'} <= seen)
    def test_mappo_opponent_pool_is_seeded_and_uses_observation_only_policies(self):
        first = Collector(442, n_envs=8, critic_mode='centralized', opponent='pool', ruleset='v0.3')
        second = Collector(442, n_envs=8, critic_mode='centralized', opponent='pool', ruleset='v0.3')
        self.assertEqual(first.env_opponent_labels, second.env_opponent_labels)
        self.assertTrue(set(first.env_opponent_labels) <= {'fixed','balanced','aggressive'})
        self.assertEqual({name for name,_ in first.opponent_pool}, {'fixed','balanced','aggressive'})
        rng=random.Random(442 ^ 0x51A6E)
        self.assertEqual(first.env_opponent_labels,[rng.choice(first.opponent_pool)[0] for _ in range(8)])
        for i, (label, agent) in enumerate(zip(first.env_opponent_labels, first.env_opponents)):
            game=first.games[i]
            self.assertEqual(game.players[game.current]['team'], first.teams[i])
            obs=game.observe(game.current)
            self.assertIn(agent.choose_action(obs), obs['legal_actions'])
            self.assertIn(label, {'fixed','balanced','aggressive'})
        restored = deepcopy(first)
        for i in range(8):
            first.reset(i)
            restored.reset(i)
            self.assertEqual(first.env_opponent_labels[i], restored.env_opponent_labels[i])
        import torch
        torch.set_num_threads(1)
        first.collect(Actor(8,3),Critic(8,3),64)
        self.assertGreater(first.completed_games,0)
        self.assertEqual(sum(first.opponent_game_counts.values()),first.completed_games)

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
