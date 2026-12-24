"""Meaningful checks for expanded paper-method adaptations."""
import copy,json,tempfile,unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
import torch
from sgs2v2.engine import Game
from sgs2v2.agents.mappo import features_v2 as codec
from sgs2v2.agents.paper_vdma.networks import RecurrentActor,make_critic,actor_distribution
from sgs2v2.agents.paper_vdma.agent import PaperVDMAAgent
from experiments.training.paper_vdma.collector import Collector,n_step_targets,team_potential,critic_features
from experiments.training.paper_vdma.train import main,update,evaluate
from experiments.training.paper_vdma.run_expanded_study import VARIANTS,command,paired_delta,evaluate_checkpoint

class ExpandedPaperTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):torch.set_num_threads(1)

    def test_n_step_returns_stop_at_terminal_and_bootstrap_short_chunk(self):
        r=np.array([[0.],[0.],[1.],[9.]])
        d=np.array([[0.],[0.],[1.],[0.]])
        v=np.array([[2.],[3.],[999.],[5.]])
        np.testing.assert_allclose(n_step_targets(r,d,v,.5,8).numpy().ravel(),[.25,.5,1.,11.5])
        np.testing.assert_allclose(n_step_targets(r,d,v,.5,2).numpy().ravel(),[.75,.5,1.,11.5])
        np.testing.assert_allclose(n_step_targets(r,d,v,.5,1).numpy(),r+.5*(1-d)*v)

    def test_potential_telescopes_and_terminal_is_zero(self):
        g=Game(21,ruleset='v0.2');team=g.players[g.current]['team'];start=team_potential(g,team)
        total=0.;discount=1.;gamma=.999
        from sgs2v2.agents.probability.agent import HeuristicAgent
        bot=HeuristicAgent()
        while not g.terminal:
            before=team_potential(g,team);g.step(bot.choose_action(g.observe(g.current)))
            total+=discount*(gamma*team_potential(g,team)-before);discount*=gamma
        self.assertEqual(team_potential(g,team),0.)
        self.assertAlmostEqual(total,-start,places=9)

    def test_mixer_monotonicity_and_dead_teammate_gradient_v2(self):
        net=make_critic('vdma_core',16,8,2)
        values=torch.randn(3,2,requires_grad=True);states=torch.randn(3,codec.CRITIC_DIM)
        gradient=torch.autograd.grad(net.mix(values,states).sum(),values)[0]
        self.assertTrue((gradient>0).all())
        local=torch.randn(3,2,codec.OBS_DIM+codec.ACTION_DIM+4,requires_grad=True)
        alive=torch.tensor([[1.,0.]]*3)
        grad=torch.autograd.grad(net(local,states,alive).sum(),local)[0]
        self.assertEqual(float(grad[:,1].abs().sum()),0.)

    def test_deployment_hidden_hands_and_private_memory_isolation_v2(self):
        g=Game(19,ruleset='v0.2');obs=g.observe(g.current);changed=copy.deepcopy(obs)
        for p in changed['players']:
            if p['seat']!=obs['viewer']:p['hand']=['peach']*20
        actor=RecurrentActor(16,2)
        aa=PaperVDMAAgent(actor=actor);bb=PaperVDMAAgent(actor=actor)
        self.assertEqual(aa.choose_action(obs),bb.choose_action(changed))
        torch.testing.assert_close(aa.memory,bb.memory,rtol=0,atol=0)
        seat=next(p['seat'] for p in g.players if p['seat']!=g.current)
        with self.assertRaises(ValueError):aa.choose_action(g.observe(seat))
        with self.assertRaises(ValueError):PaperVDMAAgent(actor=RecurrentActor(16,1)).choose_action(obs)

    def test_all_four_variants_update_finite_parameters_and_use_v2_actions(self):
        for variant,(mode,n,reward) in VARIANTS.items():
            torch.manual_seed(8);actor=RecurrentActor(16,2);critic=make_critic(mode,16,8,2)
            collector=Collector(11,2,16,'v0.2',n,reward)
            target=copy.deepcopy(critic).requires_grad_(False)
            before=[p.detach().clone() for p in actor.parameters()]
            data=collector.collect(actor,critic,target,64,.999)
            metrics=update(actor,critic,torch.optim.Adam(actor.parameters()),torch.optim.Adam(critic.parameters()),data)
            self.assertTrue(all(np.isfinite(v) for v in metrics.values()),variant)
            self.assertTrue(any(not torch.equal(a,b) for a,b in zip(before,actor.parameters())),variant)
            self.assertEqual(data['targets'].shape,(64,2))
            self.assertTrue(all(not m.requires_grad for env in collector.memories for m in env))

    def test_resume_matches_uninterrupted_n_step_shaped_training_and_archives(self):
        with tempfile.TemporaryDirectory() as tmp:
            roots=[Path(tmp)/'full',Path(tmp)/'resumed']
            args=['--ruleset','v0.2','--steps','64','--n-envs','2','--horizon','8','--hidden','16','--mix-hidden','8',
                  '--return-steps','8','--reward-mode','potential','--eval-every','32','--eval-pairs','0','--archive-full']
            def run(root,extra=()):
                with patch('sys.argv',['train','--out',str(root),*args,*extra]):main()
            run(roots[0]);run(roots[1],['--stop-after-updates','2']);run(roots[1],['--resume'])
            states=[torch.load(r/'latest.pt',weights_only=False) for r in roots]
            for section in ('actor','critic','target'):
                for key in states[0][section]:torch.testing.assert_close(states[0][section][key],states[1][section][key],rtol=0,atol=0)
            self.assertEqual(states[0]['collector'].episodes,states[1]['collector'].episodes)
            self.assertEqual(len(list(roots[0].glob('full_step_*.pt'))),2)
            agent=PaperVDMAAgent(roots[1]/'actor_latest.pt');g=Game(31,ruleset='v0.2')
            self.assertIn(agent.choose_action(g.observe(g.current)),g.legal_actions())

    def test_validation_and_blind_evaluator_agree_and_keep_paired_rows(self):
        with tempfile.TemporaryDirectory() as tmp:
            actor=RecurrentActor(16,2);path=Path(tmp)/'actor.pt'
            torch.save(dict(paper_version=1,feature_version=2,hidden=16,actor=actor.state_dict()),path)
            for opponent in ('balanced','fixed','aggressive','random'):
                a=evaluate(actor,1,110000000,'v0.2',opponent,True)
                b=evaluate_checkpoint(path,opponent,1,110000000)
                self.assertEqual(a['wins'],b['wins'],opponent)
                self.assertEqual([(r['seed'],r['candidate_team'],r['win']) for r in a['rows']],[(r['seed'],r['candidate_team'],r['win']) for r in b['rows']])
            self.assertEqual(b['games'],2)

    def test_ablation_commands_and_paired_statistics(self):
        args=SimpleNamespace(steps=2000000,n_envs=8,horizon=32,hidden=64,mix_hidden=32,eval_every=100000,validation_pairs=30,validation_seed=109000000)
        a=command(Path('out'),'vdma_td1',11,args);b=command(Path('out'),'vdma_td8',11,args)
        self.assertEqual(sum(x!=y for x,y in zip(a,b)),1)
        rows=[dict(seed=s,candidate_team=t,win=1) for s in range(4) for t in (0,1)]
        ref=[dict(r,win=0) for r in rows]
        result=paired_delta([dict(rows=rows)]*3,[dict(rows=ref)]*3,100)
        self.assertEqual(result['delta'],1.)
        self.assertEqual(result['ci95'],[1.,1.])
        with self.assertRaises(ValueError):paired_delta([dict(rows=rows)],[dict(rows=ref[:-1])],10)

if __name__=='__main__':unittest.main()
