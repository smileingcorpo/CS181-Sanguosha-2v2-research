"""ISMCTS availability, information boundaries and equal-work simulation controls."""
from copy import deepcopy
import math
import random
import unittest
from unittest.mock import patch

from sgs2v2.engine import Game
from sgs2v2.agents.mcts.agent import (InformationSetMCTSAgent, Edge, Node,
    action_key, root_action_priors, select_edge)
from sgs2v2.agents.mcts.common import PosteriorWorlds, simulation_value, observe_transition_key
from sgs2v2.agents.rollout.budgeted import BudgetedFlatRolloutAgent


class MCTSTests(unittest.TestCase):
    def test_invalid_parameters(self):
        for cls in (InformationSetMCTSAgent,BudgetedFlatRolloutAgent):
            for kwargs in ({'budget':0},{'budget':True},{'horizon':0},{'seed':-1},{'evaluator':'invalid'}):
                with self.assertRaises(ValueError):cls(**kwargs)
        for exploration in (-1.,float('inf'),float('nan')):
            with self.assertRaises(ValueError):InformationSetMCTSAgent(exploration=exploration)
        for prior_strength in (-1.,float('inf'),float('nan')):
            with self.assertRaises(ValueError):InformationSetMCTSAgent(root_prior_strength=prior_strength)

    def test_uct_uses_team_sign_and_counts_only_legal_availability(self):
        a,b={'type':'a'},{'type':'b'}
        node=Node(edges={action_key(a):Edge(a,visits=10,value_sum=8.,availability=10),
                         action_key(b):Edge(b,visits=10,value_sum=2.,availability=10)})
        best,expanded=select_edge(node,[a,b],True,random.Random(1),exploration=0.)
        self.assertEqual(best.action,a);self.assertFalse(expanded)
        best,_=select_edge(node,[a,b],False,random.Random(1),exploration=0.)
        self.assertEqual(best.action,b)
        before=node.edges[action_key(b)].availability
        best,_=select_edge(node,[a],False,random.Random(1),exploration=0.)
        self.assertEqual(best.action,a)
        self.assertEqual(node.edges[action_key(b)].availability,before)
        self.assertEqual(node.edges[action_key(a)].availability,before+1)

    def test_unvisited_legal_actions_are_expanded_before_uct(self):
        a,b={'type':'a'},{'type':'b'}
        node=Node(edges={action_key(a):Edge(a,visits=100,value_sum=100.,availability=100)})
        chosen,expanded=select_edge(node,[a,b],True,random.Random(0))
        self.assertTrue(expanded);self.assertEqual(chosen.action,b)
        self.assertEqual(chosen.availability,1)

    def test_root_prior_is_normalized_legal_and_observation_only(self):
        game=Game(41);viewer=game.current;obs=game.observe(viewer)
        priors=root_action_priors(obs)
        self.assertEqual(set(priors),{action_key(a) for a in obs['legal_actions']})
        self.assertAlmostEqual(sum(priors.values()),1.)
        self.assertTrue(all(0.<value<=1. for value in priors.values()))
        other=next(p['seat'] for p in game.players if p['seat']!=viewer)
        changed=game.clone()
        changed.players[other]['hand'][0],changed.deck[0]=changed.deck[0],changed.players[other]['hand'][0]
        self.assertEqual(game.observe(viewer),changed.observe(viewer))
        self.assertEqual(priors,root_action_priors(changed.observe(viewer)))

    def test_root_prior_changes_only_search_allocation_and_stays_legal(self):
        game=Game(51);obs=game.observe(game.current)
        plain=InformationSetMCTSAgent(budget=128,horizon=12,seed=18)
        guided=InformationSetMCTSAgent(budget=128,horizon=12,seed=18,root_prior_strength=1.)
        self.assertIn(plain.choose_action(obs),obs['legal_actions'])
        self.assertIn(guided.choose_action(obs),obs['legal_actions'])
        self.assertTrue(all('prior' not in row for row in plain.last_scores))
        self.assertAlmostEqual(sum(row['prior'] for row in guided.last_scores),1.)
        self.assertEqual(plain.last_stats.engine_steps,guided.last_stats.engine_steps)

    def test_same_observation_same_action_despite_changed_true_hidden_allocation(self):
        game=Game(41);viewer=game.current;before=game.full_state()
        other=next(p['seat'] for p in game.players if p['seat']!=viewer)
        changed=game.clone()
        changed.players[other]['hand'][0],changed.deck[0]=changed.deck[0],changed.players[other]['hand'][0]
        self.assertEqual(game.observe(viewer),changed.observe(viewer))
        for cls in (InformationSetMCTSAgent,BudgetedFlatRolloutAgent):
            a=cls(budget=256,horizon=16,seed=77)
            b=cls(budget=256,horizon=16,seed=77)
            self.assertEqual(a.choose_action(game.observe(viewer)),b.choose_action(changed.observe(viewer)))
            self.assertEqual(a.last_scores,b.last_scores)
        self.assertEqual(before,game.full_state())

    def test_work_budget_root_backprop_and_simulation_accounting(self):
        game=Game(42);obs=game.observe(game.current)
        for cls in (InformationSetMCTSAgent,BudgetedFlatRolloutAgent):
            agent=cls(budget=1024,horizon=16,seed=4)
            action=agent.choose_action(obs)
            stats=agent.last_stats
            self.assertIn(action,obs['legal_actions'])
            self.assertEqual(stats.engine_steps,1024)
            self.assertEqual(stats.simulations,stats.terminal_simulations+stats.truncated_simulations)
            self.assertEqual(sum(r['visits'] for r in agent.last_scores),stats.simulations)
            self.assertGreater(stats.visited_root_actions,1)
            self.assertTrue(all(r['value'] is None or 0<=r['value']<=1 for r in agent.last_scores))
            self.assertLessEqual(stats.maximum_tree_depth,16)
            if cls is InformationSetMCTSAgent:
                self.assertEqual(agent.last_root.visits,stats.simulations)
                self.assertGreater(stats.maximum_tree_depth,1)
                self.assertGreater(stats.tree_nodes,1)
                self.assertLessEqual(stats.tree_selection_steps,stats.engine_steps)
                self.assertTrue(all(e.visits<=e.availability for e in agent.last_root.edges.values()))
            else:
                counts=[r['visits'] for r in agent.last_scores]
                self.assertLessEqual(max(counts)-min(counts),1)

    def test_observer_key_branches_public_and_own_private_outcomes_not_opponent_cards(self):
        game=Game(43);viewer=game.current
        original=observe_transition_key(game,viewer)
        hidden=game.clone();other=(viewer+1)%4
        hidden.players[other]['hand'][0],hidden.deck[0]=hidden.deck[0],hidden.players[other]['hand'][0]
        self.assertEqual(original,observe_transition_key(hidden,viewer))
        changed=game.clone();changed.players[other]['hp']-=1
        self.assertNotEqual(original,observe_transition_key(changed,viewer))
        changed=game.clone();changed.players[viewer]['hand'].append(changed.deck.pop())
        self.assertNotEqual(original,observe_transition_key(changed,viewer))
        private=game.clone();private._event('stolen_hand',public=False,visible_to=[viewer],card='kill',source=other,target=viewer)
        self.assertNotEqual(original,observe_transition_key(private,viewer))
        private=game.clone();private._event('stolen_hand',public=False,visible_to=[other],card='kill',source=other,target=(other+1)%4)
        self.assertEqual(original,observe_transition_key(private,viewer))

    def test_worlds_preserve_exact_known_card_evidence_and_card_conservation(self):
        game=Game(41);viewer=game.current;obs=game.observe(viewer);other=(viewer+1)%4
        card=game.players[other]['hand'][0]
        obs['log'].append({'kind':'stolen_hand','source':other,'target':viewer,'card':card})
        sampler=PosteriorWorlds(obs,15)
        for index in range(5):
            sim=sampler.sample(index)
            self.assertIn(card,sim.players[other]['hand'])
            self.assertEqual(sim.card_conservation(),game.card_conservation())
            self.assertEqual(sim.legal_actions(),obs['legal_actions'])

    def test_terminal_values_and_nonterminal_cutoff_are_not_draw_records(self):
        game=Game(44);team=game.players[game.current]['team']
        value=simulation_value(game,team)
        self.assertGreaterEqual(value,.025-1e-8);self.assertLessEqual(value,.975+1e-8)
        for winner,expected in [(team,1.),(1-team,0.),(None,.5)]:
            game.terminal=True;game.winner=winner
            self.assertEqual(simulation_value(game,team),expected)
        agent=InformationSetMCTSAgent(budget=1,horizon=1,seed=3)
        live=Game(41);action=agent.choose_action(live.observe(live.current))
        self.assertIn(action,live.legal_actions())
        self.assertEqual(agent.last_stats.engine_steps,1)
        self.assertEqual(agent.last_stats.truncated_simulations,1)
        self.assertEqual(agent.last_stats.terminal_simulations,0)

    def test_tree_learns_opponent_punishment_and_backpropagates_root_team_values(self):
        class Toy:
            def __init__(self):
                self.players=[{'team':0},{'team':1}]
                self.current=0;self.state='root';self.terminal=False;self.winner=None;self.log=[]
            def legal_actions(self):
                return [{'type':x} for x in (('risky','safe') if self.state=='root' else ('punish','blunder'))]
            def step(self,action):
                if action['type']=='risky':self.state='enemy';self.current=1
                else:
                    self.terminal=True
                    self.winner=None if action['type']=='safe' else 1 if action['type']=='punish' else 0
        obs={'viewer':0,'current_player':0,'terminal':False,'team':0,'legal_actions':Toy().legal_actions()}
        with patch('sgs2v2.agents.mcts.agent.PosteriorWorlds') as sampler, \
             patch('sgs2v2.agents.mcts.agent.observe_transition_key',side_effect=lambda game,viewer:game.state):
            sampler.return_value.sample.side_effect=lambda index:Toy()
            agent=InformationSetMCTSAgent(budget=1024,horizon=4,seed=9)
            action=agent.choose_action(obs)
        self.assertEqual(action,{'type':'safe'})
        risky=agent.last_root.edges[action_key({'type':'risky'})]
        safe=agent.last_root.edges[action_key({'type':'safe'})]
        self.assertGreater(safe.visits,risky.visits)
        self.assertAlmostEqual(safe.value_sum/safe.visits,.5)
        opponent=next(iter(risky.outcomes.values()))
        self.assertGreater(opponent.edges[action_key({'type':'punish'})].visits,
                           opponent.edges[action_key({'type':'blunder'})].visits)

    def test_single_legal_action_uses_no_simulation_budget(self):
        game=Game(41);obs=game.observe(game.current);obs['legal_actions']=obs['legal_actions'][:1]
        for cls in (InformationSetMCTSAgent,BudgetedFlatRolloutAgent):
            agent=cls(budget=64)
            self.assertEqual(agent.choose_action(obs),obs['legal_actions'][0])
            self.assertEqual(agent.last_stats.engine_steps,0)
            self.assertEqual(agent.last_stats.simulations,0)


if __name__=='__main__':unittest.main()
