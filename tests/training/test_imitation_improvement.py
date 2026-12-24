from argparse import Namespace
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import numpy as np
import torch
from sgs2v2.agents.mappo.networks import Actor,Critic,distribution
from sgs2v2.agents.probability.agent import HeuristicAgent
from experiments.training.rollouts import Collector
from experiments.training.train_mappo import ppo_update
from experiments.training.evaluate import evaluate_actor
from experiments.training.imitation_warmstart import generate,accuracy

class ImitationImprovementTests(unittest.TestCase):
    def test_teacher_labels_are_legal_and_ppo_auxiliary_is_explicit(self):
        torch.set_num_threads(1);a=Actor(16,2);v=Critic(16,2)
        c=Collector(45,n_envs=2,ruleset='v0.2');c.teacher=HeuristicAgent()
        b=c.collect(a,v,8)
        self.assertEqual(b['teacher_actions'].shape,(8,2))
        for t in range(8):
            for i in range(2):self.assertLess(b['teacher_actions'][t,i],len(b['action_features'][t][i]))
        args=Namespace(gamma=1.,gae_lambda=.95,epochs=1,minibatch=8,clip=.2,entropy=.01,target_kl=.03,current_expert_coef=.2)
        m=ppo_update(a,v,torch.optim.Adam(a.parameters()),torch.optim.Adam(v.parameters()),b,args,'cpu')
        self.assertGreater(m['expert_loss'],0.)
        self.assertEqual(m['expert_coefficient'],.2)
        self.assertTrue(all(np.isfinite(x) for x in m.values()))
        c.teacher=None;b=c.collect(a,v,2);self.assertNotIn('teacher_actions',b)

    def test_demonstrations_reload_without_pickle_and_split_entire_games(self):
        torch.set_num_threads(1)
        with TemporaryDirectory() as d:
            p=Path(d)/'data.pt';a=generate(2,76150000,p);b=generate(2,76150000,p)
            self.assertTrue(torch.equal(a['labels'],b['labels']))
            self.assertEqual(a['offsets'][-1],len(a['actions']))
            for i,label in enumerate(a['labels']):self.assertLess(int(label),int(a['offsets'][i+1]-a['offsets'][i]))
            result=accuracy(Actor(16,2),a)
            self.assertGreaterEqual(result['macro_phase_accuracy'],0.)
            self.assertLessEqual(result['macro_phase_accuracy'],1.)

    def test_disabled_auxiliary_matches_frozen_original_update_exactly(self):
        import ast,copy,math
        from experiments.training.rollouts import gae
        original=Path('generated_data/expanded_long_tasks_20261215/source_snapshot/experiments/training/train_mappo.py')
        if not original.exists():self.skipTest('Original frozen experiment not available')
        node=next(n for n in ast.parse(original.read_text(encoding='utf-8')).body if isinstance(n,ast.FunctionDef) and n.name=='ppo_update')
        namespace=dict(np=np,torch=torch,math=math,gae=gae,distribution=distribution)
        exec(compile(ast.Module(body=[node],type_ignores=[]),str(original),'exec'),namespace)
        torch.set_num_threads(1);torch.manual_seed(54)
        a=Actor(16,2);v=Critic(16,2);b=Collector(54,n_envs=2,ruleset='v0.2').collect(a,v,8)
        aa=copy.deepcopy(a);vv=copy.deepcopy(v)
        args=Namespace(gamma=1.,gae_lambda=.95,epochs=2,minibatch=8,clip=.2,entropy=.01,target_kl=.03)
        np.random.seed(876)
        old=namespace['ppo_update'](a,v,torch.optim.Adam(a.parameters()),torch.optim.Adam(v.parameters()),b,args,'cpu')
        np.random.seed(876)
        new=ppo_update(aa,vv,torch.optim.Adam(aa.parameters()),torch.optim.Adam(vv.parameters()),b,args,'cpu')
        self.assertEqual(old,new)
        self.assertTrue(all(torch.equal(x,y) for x,y in zip(a.parameters(),aa.parameters())))
        self.assertTrue(all(torch.equal(x,y) for x,y in zip(v.parameters(),vv.parameters())))

    def test_fixed_opponent_and_raw_test_rows(self):
        torch.set_num_threads(1)
        result=evaluate_actor(Actor(16,2),pairs=1,seed=97990000,opponent='fixed',return_rows=True)
        self.assertEqual(len(result['rows']),2)
        self.assertEqual({r['candidate_team'] for r in result['rows']},{0,1})
        self.assertEqual(result['games'],2)
        with self.assertRaises(ValueError):evaluate_actor(Actor(16,2),pairs=1,opponent='invalid')

if __name__=='__main__':unittest.main()