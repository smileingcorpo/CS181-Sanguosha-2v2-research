import copy
import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch
import numpy as np
import torch
from sgs2v2.engine import Game
from sgs2v2.agents.mappo.features import OBS_DIM, ACTION_DIM, CRITIC_DIM, encode_observation, encode_actions
from sgs2v2.agents.paper_vdma.networks import LOCAL_DIM, MonotonicCritic, RecurrentActor, make_critic, actor_distribution
from sgs2v2.agents.paper_vdma.agent import PaperVDMAAgent
from experiments.training.paper_vdma.collector import Collector, critic_features
from experiments.training.paper_vdma.train import update, main


class PaperVDMATests(unittest.TestCase):
    @classmethod
    def setUpClass(cls): torch.set_num_threads(1)

    def test_mixer_strictly_monotonic_at_fixed_state_and_dead_mask_has_zero_gradient(self):
        torch.manual_seed(1)
        net=MonotonicCritic(16,8)
        values=torch.randn(7,2,requires_grad=True); states=torch.randn(7,CRITIC_DIM)
        gradient=torch.autograd.grad(net.mix(values,states).sum(),values)[0]
        self.assertTrue((gradient>0).all())
        local=torch.randn(7,2,LOCAL_DIM,requires_grad=True)
        alive=torch.tensor([[1.,0.]]*7)
        grad=torch.autograd.grad(net(local,states,alive).sum(),local)[0]
        self.assertTrue(torch.equal(grad[:,1],torch.zeros_like(grad[:,1])))
        self.assertGreater(float(grad[:,0].abs().sum()),0)

    def test_actor_features_and_actions_cannot_read_injected_enemy_hands(self):
        game=Game(127);obs=game.observe(game.current);changed=copy.deepcopy(obs)
        for p in changed['players']:
            if p['seat']!=changed['viewer']:p['hand']=['peach']*20
        actor=RecurrentActor(16)
        def run(o):
            return actor_distribution(actor,[encode_observation(o)],[np.zeros(ACTION_DIM,np.float32)],
                [torch.zeros(16)],[encode_actions(o)])[0].probs
        torch.testing.assert_close(run(obs),run(changed),rtol=0,atol=0)

    def test_private_recurrent_memory_is_per_seat_and_reset_is_explicit(self):
        game=Game(113);agent=PaperVDMAAgent(actor=RecurrentActor(16));obs=game.observe(game.current)
        agent.choose_action(obs)
        self.assertGreater(float(agent.memory.abs().sum()),0)
        other=copy.deepcopy(obs);other['viewer']=(obs['viewer']+1)%4
        with self.assertRaises(ValueError):agent.choose_action(other)
        separate=PaperVDMAAgent(actor=agent.actor)
        self.assertEqual(float(separate.memory.abs().sum()),0)
        agent.reset();self.assertIsNone(agent.viewer)
        self.assertEqual(float(agent.memory.abs().sum()),0)

    def test_critic_handles_eliminated_teammate_without_requesting_dead_seat_distance(self):
        game=Game(42);team=game.players[game.current]['team']
        seat=next(p['seat'] for p in game.players if p['team']==team and p['seat']!=game.current)
        game.players[seat]['alive']=False;game.players[seat]['hp']=0
        previous=[np.zeros(ACTION_DIM,np.float32) for _ in range(4)]
        local,state,alive=critic_features(game,team,previous)
        self.assertEqual(local.shape,(2,LOCAL_DIM));self.assertEqual(state.shape,(CRITIC_DIM,))
        index=[p['seat'] for p in game.players if p['team']==team].index(seat)
        self.assertEqual(alive[index],0);self.assertTrue(np.isfinite(local).all())
        self.assertTrue((local[index,:OBS_DIM]==0).all())

    def test_random_opponent_plays_opening_before_allied_decision_and_on_reset(self):
        for ruleset in ('v0.1', 'v0.2', 'v0.3'):
            with self.subTest(ruleset=ruleset):
                collector = Collector(11, 2, 8, ruleset=ruleset, opponent='random')
                self.assertIsNone(collector.opponent)
                for index in (0, 1):
                    collector.reset(index)
                    game = collector.games[index]
                    self.assertFalse(game.terminal)
                    self.assertEqual(game.players[game.current]['team'], collector.teams[index])
                    self.assertTrue(game.legal_actions())

    def test_collection_updates_actor_and_critic_uses_real_decisions_and_terminal_mask(self):
        for mode in ('vdma_core','recurrent_ac'):
            torch.manual_seed(9)
            actor=RecurrentActor(16);critic=make_critic(mode,16,8)
            target=copy.deepcopy(critic).requires_grad_(False)
            collector=Collector(11,2,16)
            before=[p.detach().clone() for p in actor.parameters()]
            critic_before=[p.detach().clone() for p in critic.parameters()]
            data=collector.collect(actor,critic,target,64,.999)
            self.assertEqual(tuple(data['values'].shape),(64,2))
            terminal=data['dones'].astype(bool)
            self.assertGreater(int(terminal.sum()),0)
            np.testing.assert_array_equal(data['targets'].numpy()[terminal],data['rewards'][terminal])
            self.assertTrue(all(not m.requires_grad for env in collector.memories for m in env))
            metrics=update(actor,critic,torch.optim.Adam(actor.parameters()),torch.optim.Adam(critic.parameters()),data)
            self.assertTrue(any(not torch.equal(a,b) for a,b in zip(before,actor.parameters())))
            self.assertTrue(any(not torch.equal(a,b) for a,b in zip(critic_before,critic.parameters())))
            self.assertTrue(all(np.isfinite(v) for v in metrics.values()))

    def test_full_checkpoint_resume_matches_continuous_parameters_metrics_and_deployment(self):
        with tempfile.TemporaryDirectory() as tmp:
            roots=[Path(tmp)/'continuous',Path(tmp)/'resumed']
            args=['--steps','64','--n-envs','2','--horizon','8','--hidden','16','--mix-hidden','8',
                  '--target-every','24','--eval-every','32','--eval-pairs','0']
            def train(root,extra=()):
                with patch('sys.argv',['train','--out',str(root),*args,*extra]):main()
            train(roots[0]);train(roots[1],['--stop-after-updates','2']);train(roots[1],['--resume'])
            states=[torch.load(p/'latest.pt',weights_only=False) for p in roots]
            for section in ('actor','critic','target'):
                for key in states[0][section]:
                    torch.testing.assert_close(states[0][section][key],states[1][section][key],rtol=0,atol=0)
            import json
            metrics=[[json.loads(s) for s in (p/'metrics.jsonl').read_text().splitlines()] for p in roots]
            for rows in metrics:
                for row in rows:row.pop('elapsed_seconds')
            self.assertEqual(metrics[0],metrics[1])
            agents=[PaperVDMAAgent(p/'actor_latest.pt') for p in roots]
            game=Game(1234);obs=game.observe(game.current)
            self.assertEqual(agents[0].choose_action(obs),agents[1].choose_action(obs))
            payload=torch.load(roots[0]/'actor_latest.pt',weights_only=True)
            self.assertNotIn('critic',payload);self.assertNotIn('collector',payload)


if __name__=='__main__':unittest.main()
