from argparse import Namespace
from copy import deepcopy
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
import numpy as np
import torch

from sgs2v2.agents.mappo.networks import Actor,Critic
from experiments.training.rollouts import Collector
from experiments.training.train_mappo import ppo_update
from experiments.training.warmstart_v03 import generate,accuracy
from experiments.training.run_v03_improvement import command
from experiments.evaluation.structural_probability_study import plan,run_pair
from sgs2v2.agents.probability.structured_fixed import StructuralParams,StructuredProbabilityFixedAgent
from tests.engine.test_physical_cards import setup_game


class ImprovementTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):torch.set_num_threads(1)

    def test_structural_flags_and_distinct_ablation_plan(self):
        with self.assertRaises(ValueError):StructuralParams(corrected=1)
        groups=plan();self.assertEqual(len(groups),11)
        self.assertEqual(len({str(g['params']) for g in groups}),len(groups))

    def test_kill_rescue_gain_only_if_hit(self):
        obs=setup_game({0:['kill']},hp={1:1}).observe(0)
        action=next(a for a in obs['legal_actions'] if a['type']=='use_kill' and a['target']==1)
        agent=StructuredProbabilityFixedAgent()
        agent.last_beliefs=SimpleNamespace(hand_samples=[{1:{'dodge':1,'peach':1}}])
        self.assertAlmostEqual(agent.score_action(obs,action),.95-agent._cost(obs,'kill'))
        agent.last_beliefs=SimpleNamespace(hand_samples=[{1:{'peach':1}}])
        expected=2.5+2.8*.75+.55-agent._cost(obs,'kill')
        self.assertAlmostEqual(agent.score_action(obs,action),expected)

    def test_duel_can_be_considered_without_own_kill(self):
        obs=setup_game({0:['duel']}).observe(0)
        agent=StructuredProbabilityFixedAgent(StructuralParams(True,True),samples=16,seed=3)
        chosen=agent.choose_action(obs)
        self.assertEqual(chosen['type'],'use_duel')
        self.assertEqual(agent.last_trace['fixed']['type'],'end_play')

    def test_aoe_considers_critical_ally_only_through_sampled_risk(self):
        obs=setup_game({0:['archery_attack']},hp={3:1}).observe(0)
        agent=StructuredProbabilityFixedAgent(StructuralParams(True,True),samples=8)
        action=agent.choose_action(obs)
        self.assertIn(action,obs['legal_actions'])
        evaluated=agent.last_trace['evaluated']
        self.assertTrue(any(r['action']['type']=='use_archery_attack' for r in evaluated))

    def test_structural_whole_pairs_are_legal(self):
        for name in ('structure_100','structure_010','joint_1'):
            g=next(g for g in plan() if g['id']==name)
            result=run_pair((g,830,2))
            self.assertEqual(len(result['rows']),2)

    def test_v3_demonstration_codec_reload(self):
        with TemporaryDirectory() as directory:
            p=Path(directory)/'data.pt'
            data=generate(3,101050000,p);reload=generate(3,101050000,p)
            self.assertTrue(torch.equal(data['labels'],reload['labels']))
            self.assertEqual(data['observations'].shape[1],611)
            self.assertEqual(data['actions'].shape[1],66)
            self.assertGreaterEqual(accuracy(Actor(16,3),data)['accuracy'],0.)
            with self.assertRaises(ValueError):generate(4,101050000,p)

    def test_choice_only_ppo_updates_and_reports(self):
        actor,critic=Actor(16,3),Critic(16,3)
        rollout=Collector(5,2,ruleset='v0.3',opponent='fixed').collect(actor,critic,8)
        args=Namespace(gamma=1.,gae_lambda=.95,epochs=1,minibatch=8,clip=.2,entropy=.01,target_kl=.03,
                       choice_only_actor=True,current_entropy=.002,entropy_final=.001)
        m=ppo_update(actor,critic,torch.optim.Adam(actor.parameters()),torch.optim.Adam(critic.parameters()),rollout,args,'cpu')
        self.assertTrue(all(np.isfinite(v) for v in m.values()))
        self.assertEqual(m['entropy_coefficient'],.002)
        self.assertLessEqual(m['choice_fraction'],1.)

    def test_pure_route_retains_original_optimizer_settings(self):
        args=Namespace(steps=2000000,eval_every=100000,eval_pairs=50,final_pairs=100)
        _,pure=command(Path('generated_data/unit'), 'long',733,args)
        _,warm=command(Path('generated_data/unit'), 'warm',733,args)
        self.assertNotIn('--init-actor',pure)
        self.assertNotIn('--choice-only-actor',pure)
        self.assertIn('--choice-only-actor',warm)
        self.assertIn('--expert-policy',warm)


if __name__=='__main__':unittest.main()
