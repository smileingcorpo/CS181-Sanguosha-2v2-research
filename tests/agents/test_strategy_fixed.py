import math
import unittest
from collections import Counter

from sgs2v2.agents.baselines.fixed import FixedRuleAgent
from sgs2v2.agents.probability.strategy_fixed import HandModel, StrategyFixedAgent
from tests.engine.test_physical_cards import setup_game


class StrategyFixedTests(unittest.TestCase):
    def test_dismantle_actual_obstruction_to_kill_and_steal(self):
        g = setup_game(hands={0: ['kill', 'steal', 'dismantle'], 1: ['peach'], 2: ['dodge']}, hp={2: 1})
        horse = next(c for c in g.deck if c.kind == 'defensive_horse')
        g.deck.remove(horse)
        g.players[1]['equipment']['defensive_horse'] = horse
        obs = g.observe(0)
        self.assertEqual(FixedRuleAgent().choose_action(obs)['target'], 2)
        agent = StrategyFixedAgent('reach', 'public')
        choice = agent.choose_action(obs)
        self.assertEqual((choice['type'], choice['target'], choice['choice']),
                         ('use_dismantle', 1, 'defensive_horse'))
        g.step(choice)
        unlocked = {(a['type'], a.get('target')) for a in g.legal_actions()}
        self.assertTrue({('use_kill', 1), ('use_steal', 1)} <= unlocked)
        self.assertEqual(g.card_conservation(), Counter(g.card_counts))

    def test_duel_is_winnable_without_kill_if_target_cannot_respond(self):
        g = setup_game(hands={0: ['duel'], 2: ['kill']})
        obs = g.observe(0)
        self.assertEqual(FixedRuleAgent().choose_action(obs)['type'], 'end_play')
        self.assertEqual(StrategyFixedAgent('combat', 'marginal').choose_action(obs),
                         {'type': 'use_duel', 'target': 1})

    def test_veto_certain_losing_duel_and_keep_other_choices_legal(self):
        g = setup_game(hands={0: ['duel', 'kill'], 1: ['kill', 'kill']}, hp={0: 1})
        g.players[2]['alive'] = False
        g.players[2]['hp'] = 0
        horse = next(c for c in g.deck if c.kind == 'defensive_horse')
        g.deck.remove(horse)
        g.players[1]['equipment']['defensive_horse'] = horse
        g.discard_pile.extend(g.deck)
        g.deck.clear()
        obs = g.observe(0)
        self.assertEqual(FixedRuleAgent().choose_action(obs)['type'], 'use_duel')
        for model in ('marginal', 'map'):
            self.assertEqual(StrategyFixedAgent('all', model).choose_action(obs)['type'], 'end_play')

    def test_marginal_counts_aggregate_team_rescue_slots(self):
        g = setup_game(hands={0: ['peach'], 1: ['kill'], 2: ['kill']})
        obs = g.observe(0)
        m = HandModel(obs, 'marginal')
        k, n = m.residual['peach'], m.total
        self.assertAlmostEqual(m.none((1, 2), 'peach'), math.comb(n-k, 2)/math.comb(n, 2))
        self.assertAlmostEqual(sum(p for _, p in m.counts((1, 2), 'peach')), 1.)
        self.assertEqual(m.none((0, 3), 'peach'), 0.)

    def test_known_pick_makes_response_certain(self):
        g = setup_game(hands={0: ['kill'], 1: ['dodge']})
        # A public grace pick is retained in viewer-visible history.
        g._event('grace_pick', seat=1, card=g.players[1]['hand'][0])
        obs = g.observe(0)
        self.assertEqual(HandModel(obs, 'marginal').counts((1,), 'dodge'), ((1, 1.),))
        self.assertEqual(HandModel(obs, 'map').counts((1,), 'dodge'), ((1, 1.),))
        self.assertGreater(HandModel(obs, 'public').none((1,), 'dodge'), 0.)

    def test_hidden_hands_and_deck_permutations_do_not_change_choice(self):
        g = setup_game(hands={0: ['kill', 'duel'], 1: ['dodge', 'dodge'], 2: ['kill']})
        first = g.observe(0)
        g.players[1]['hand'][0], g.deck[-1] = g.deck[-1], g.players[1]['hand'][0]
        g.deck.reverse()
        other = g.observe(0)
        self.assertEqual(first, other)
        for model in ('public', 'marginal', 'map'):
            a = StrategyFixedAgent('all', model)
            self.assertEqual(a.choose_action(first), a.choose_action(other))


if __name__ == '__main__':
    unittest.main()
