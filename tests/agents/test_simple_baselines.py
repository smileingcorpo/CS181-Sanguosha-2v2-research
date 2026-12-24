import unittest
from copy import deepcopy
from unittest.mock import patch
from sgs2v2.engine import Game
from sgs2v2.agents.baselines import FixedRuleAgent, RandomAgent
from tests.engine.test_expanded_cards import position


class SimpleBaselinesTests(unittest.TestCase):
    def test_fixed_never_calls_beliefs_and_ignores_hidden_debug_and_history(self):
        g=Game(6,ruleset='v0.2');obs=g.observe(g.current);agent=FixedRuleAgent()
        with patch('sgs2v2.agents.probability.agent.observe_beliefs',side_effect=AssertionError('Inference forbidden')):
            action=agent.choose_action(obs)
        changed=deepcopy(obs);changed['log']=[{'kind':'grace_pick','seat':1,'card':'kill'}]
        changed['discard_pile']=['dodge']*12
        for p in changed['players']:
            if p['seat']!=obs['viewer']:p['hand']=['peach']*p['hand_count']
        self.assertEqual(action,agent.choose_action(changed))

    def test_fixed_saves_defends_and_drafts(self):
        a=FixedRuleAgent()
        g=position({0:['archery_attack','weapon'],1:['dodge']})
        g.step({'type':'use_archery_attack'})
        self.assertEqual(a.choose_action(g.observe(g.current)),{'type':'play_dodge'})
        g=position({0:['amazing_grace','weapon']})
        g.step({'type':'use_amazing_grace'})
        action=a.choose_action(g.observe(g.current))
        self.assertEqual(action['type'],'choose_grace')
        self.assertIn(action,g.legal_actions())

    def test_fixed_avoids_lethal_friendly_aoe_and_full_hp_equipment_replacement(self):
        g=position({0:['savage_assault','weapon']},hp={3:1})
        g.deck.remove('weapon')
        g.players[0]['equipment']['weapon']='weapon'
        a=FixedRuleAgent();action=a.choose_action(g.observe(0))
        self.assertEqual(action,{'type':'end_play'})

    def test_random_seed_reproduces_independent_streams(self):
        obs=Game(4,ruleset='v0.2').observe(0)
        a,b=RandomAgent(7),RandomAgent(7)
        self.assertEqual([a.choose_action(obs) for _ in range(30)], [b.choose_action(obs) for _ in range(30)])
        with self.assertRaises(ValueError):a.choose_action({'legal_actions':[]})

    def test_complete_games_old_and_new(self):
        for version in ('v0.1','v0.2'):
            for seed in range(6):
                g=Game(seed,ruleset=version);agents=[FixedRuleAgent(),RandomAgent(seed)]
                for _ in range(10000):
                    if g.terminal:break
                    obs=g.observe(g.current);action=agents[g.players[g.current]['team']].choose_action(obs)
                    self.assertIn(action,g.legal_actions());g.step(action)
                self.assertTrue(g.terminal)


if __name__=='__main__':unittest.main()
