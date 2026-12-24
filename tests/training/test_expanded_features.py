import unittest
from argparse import Namespace
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
import torch
from sgs2v2.engine import Game
from sgs2v2.agents.mappo.features import codec_for_version
from sgs2v2.agents.mappo.networks import Actor, Critic
from sgs2v2.agents.mappo.agent import MAPPOAgent
from experiments.training.rollouts import Collector
from experiments.training.train_mappo import ppo_update


class ExpandedFeatureTests(unittest.TestCase):
    def test_observation_boundaries_and_action_distinctions(self):
        c=codec_for_version(2)
        g=Game(3,ruleset="v0.2")
        obs=g.observe(g.current)
        features=c.encode_observation(obs)
        debug=deepcopy(obs)
        for p in debug["players"]:
            if p["seat"]!=obs["viewer"]:
                p["hand"]=["duel"]*p["hand_count"]
        np.testing.assert_array_equal(features,c.encode_observation(debug))
        self.assertEqual(features.shape,(c.OBS_DIM,))
        self.assertEqual(c.encode_critic(g,obs).shape,(c.CRITIC_DIM,))
        self.assertEqual(c.encode_critic(g,obs,"local")[-56:].sum(),0.)
        a=c.encode_action({"type":"choose_grace","card":"duel"})
        b=c.encode_action({"type":"choose_grace","card":"kill"})
        self.assertFalse(np.array_equal(a,b))
        with self.assertRaises(ValueError):codec_for_version(1).encode_observation(obs)
        with self.assertRaises(ValueError):codec_for_version(2).encode_observation(Game(2).observe(0))

    def test_v2_collector_and_ppo_update(self):
        torch.set_num_threads(1)
        actor,critic=Actor(16,2),Critic(16,2)
        collector=Collector(2,n_envs=2,ruleset="v0.2")
        batch=collector.collect(actor,critic,16)
        before=[p.detach().clone() for p in actor.parameters()]
        args=Namespace(gamma=1.,gae_lambda=.95,epochs=2,minibatch=8,clip=.2,entropy=.01,target_kl=.03)
        metrics=ppo_update(actor,critic,torch.optim.Adam(actor.parameters(),lr=1e-3),
                           torch.optim.Adam(critic.parameters(),lr=1e-3),batch,args,"cpu")
        self.assertTrue(all(np.isfinite(v) for v in metrics.values()))
        self.assertTrue(any(not torch.equal(a,b) for a,b in zip(before,actor.parameters())))
        self.assertTrue(all(sum(g.card_conservation().values())==73 for g in collector.games))

    def test_checkpoint_versioned_deployment(self):
        with TemporaryDirectory() as d:
            for version in (1,2):
                path=Path(d)/f"v{version}.pt"
                actor=Actor(16,version)
                torch.save({"feature_version":version,"hidden":16,"actor":actor.state_dict()},path)
                agent=MAPPOAgent(path)
                g=Game(4,ruleset=f"v0.{version}")
                self.assertIn(agent.choose_action(g.observe(g.current)),g.legal_actions())
                wrong=Game(4,ruleset=f"v0.{3-version}")
                with self.assertRaises(ValueError):agent.choose_action(wrong.observe(wrong.current))


if __name__=="__main__":unittest.main()
