import unittest

from sgs2v2.agents.probability.strategy_fixed import HandModel, StrategyFixedAgent
from sgs2v2.agents.probability.strategy_setup import SetupStrategyAgent
from tests.engine.test_physical_cards import setup_game


class StrategySetupTests(unittest.TestCase):
    def test_setup_probabilities_can_choose_last_dodge_on_other_target(self):
        g = setup_game(hands={0: ['kill', 'dismantle'], 1: ['dodge'], 2: ['kill']}, hp={1: 2, 2: 1})
        weapon = next(c for c in g.deck if c.kind == 'weapon')
        g.deck.remove(weapon)
        g.players[0]['equipment']['weapon'] = weapon
        for target in (1, 2):
            g._event('grace_pick', seat=target, card=g.players[target]['hand'][0])
        obs = g.observe(0)
        self.assertEqual(StrategyFixedAgent('all', 'marginal').choose_action(obs)['target'], 2)
        self.assertEqual(SetupStrategyAgent('setup', 'marginal').choose_action(obs)['target'], 1)

    def test_last_team_peach_not_credited_to_the_wrong_seat(self):
        g = setup_game(hands={1: ['kill'], 2: ['peach']})
        g.discard_pile.extend(g.deck)
        g.deck.clear()
        g._event('grace_pick', seat=2, card=g.players[2]['hand'][0])
        obs = g.observe(0)
        for mode in ('marginal', 'map'):
            model = HandModel(obs, mode)
            self.assertEqual(SetupStrategyAgent.only_copy_at(model, 'peach', (1,2), 1), 0.)
            self.assertEqual(SetupStrategyAgent.only_copy_at(model, 'peach', (1,2), 2), 1.)

    def test_hold_single_kill_only_when_evidence_says_target_is_protected(self):
        g = setup_game(hands={0: ['kill'], 1: ['dodge']})
        g._event('grace_pick', seat=1, card=g.players[1]['hand'][0])
        obs = g.observe(0)
        self.assertEqual(SetupStrategyAgent('patient', 'public').choose_action(obs)['type'], 'use_kill')
        self.assertEqual(SetupStrategyAgent('patient', 'marginal').choose_action(obs)['type'], 'end_play')


if __name__ == '__main__':
    unittest.main()
