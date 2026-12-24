import unittest

from sgs2v2.engine import Game, PLAY
from sgs2v2.inference.physical_beliefs import sample_physical_beliefs
from sgs2v2.agents.probability.physical_agent import PhysicalProbabilityAgent


def controlled_game(hand_kinds=None):
    game = Game(881, ruleset='v0.3')
    hand_kinds = hand_kinds or {}
    unused = list(game.physical_inventory)
    for player in game.players:
        cards = []
        for kind in hand_kinds.get(player['seat'], ()):
            card = next(c for c in unused if c.kind == kind)
            unused.remove(card)
            cards.append(card)
        player['hand'] = cards
        player['equipment'] = dict.fromkeys(player['equipment'])
        player['judgment_area'] = []
        player['alive'] = True
        player['hp'] = 4
    game.deck = unused
    game.discard_pile = []
    game.resolving = []
    game.public_pool = []
    game.log = []
    game.current = 0
    game.phase = PLAY
    game.active_uses = 0
    game.kills_used = 0
    game.pending = None
    game.effect = None
    game.terminal = False
    game.winner = None
    game.turn_count = 1
    return game


def known_pick(seat, kind):
    return {'kind': 'grace_pick', 'seat': seat, 'card': kind}


class PhysicalBeliefTests(unittest.TestCase):
    def test_joint_hand_combo_and_duel_outcome_respect_known_history(self):
        game = controlled_game({0: ['duel'], 1: ['kill', 'dodge']})
        game.log = [known_pick(1, 'kill'), known_pick(1, 'dodge')]
        obs = game.observe(0)
        belief = sample_physical_beliefs(obs, samples=64, seed=7)
        self.assertEqual(belief.card_presence[1]['kill'], 1.0)
        self.assertEqual(belief.card_presence[1]['dodge'], 1.0)
        self.assertEqual(belief.joint_presence[1]['kill']['dodge'], 1.0)
        # The target is forced to spend a Kill, then the actor has no Kill.
        self.assertEqual(belief.duel_source_win[1], 0.0)
        action = PhysicalProbabilityAgent(samples=32, seed=9).choose_action(obs)
        self.assertIn(action, obs['legal_actions'])

    def test_exact_team_rescue_probability_includes_both_teammates(self):
        game = controlled_game({1: ['peach'], 2: ['peach']})
        game.players[1]['hp'] = 1
        game.log = [known_pick(1, 'peach'), known_pick(2, 'peach')]
        belief = sample_physical_beliefs(game.observe(0), samples=32, seed=13)
        self.assertEqual(belief.team_rescue[1], 1.0)

    def test_joint_aoe_uses_consistent_sampled_response_and_rescue_hands(self):
        game = controlled_game({0: ['savage_assault'], 1: ['kill'], 2: ['peach']})
        game.players[1]['hp'] = 1
        game.log = [known_pick(1, 'kill'), known_pick(2, 'peach')]
        obs = game.observe(0)
        beliefs = sample_physical_beliefs(obs, samples=8, seed=14)
        self.assertTrue(all(world[1].get('kill') == 1 for world in beliefs.hand_samples))
        self.assertTrue(all(world[2].get('peach') == 1 for world in beliefs.hand_samples))

        agent = PhysicalProbabilityAgent(samples=8, seed=15, joint_aoe=True)
        score = agent._score_joint_aoe(
            obs, {'type': 'use_savage_assault'}, beliefs)
        expected = (0.92 * agent.params.forced_dodge_value + 0.08 * (
            agent.params.kill_damage + agent.params.low_hp_bonus * 3 / 4 + 0.55
        ) - agent.card_value('savage_assault', obs))
        self.assertAlmostEqual(score, expected)

    def test_judgment_suit_probability_uses_current_physical_draw_pool(self):
        game = controlled_game()
        top = next(c for c in game.deck if c.suit == 'heart')
        game.deck = [top]
        game.discard_pile = [c for c in game.physical_inventory if c != top]
        belief = sample_physical_beliefs(game.observe(0), samples=8, seed=21)
        self.assertEqual(belief.judgment_top['heart'], 1.0)
        self.assertEqual(belief.judgment_top['lightning_hit'], 0.0)

    def test_empty_draw_pile_models_engine_discard_reshuffle_for_judgment(self):
        game = controlled_game()
        top = next(c for c in game.deck if c.suit == 'club')
        game.deck = []
        game.discard_pile = [top]
        game.players[0]['hand'] = [c for c in game.physical_inventory if c != top]
        belief = sample_physical_beliefs(game.observe(0), samples=16, seed=31)
        self.assertEqual(belief.judgment_top['club'], 1.0)

    def test_enhanced_agent_rejects_legacy_ruleset(self):
        with self.assertRaises(ValueError):
            PhysicalProbabilityAgent(samples=4).choose_action(Game(1).observe(0))


if __name__ == '__main__':
    unittest.main()
