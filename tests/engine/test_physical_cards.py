import json
import unittest
from collections import Counter
from pathlib import Path

from sgs2v2.engine import Game, PHYSICAL_CARD_COUNTS, PLAY
from sgs2v2.physical import PhysicalCard, build_physical_deck
from sgs2v2.agents.probability.agent import HeuristicAgent, visible_unseen_counts
from sgs2v2.agents.search.agent import BeliefSearchAgent, complete_observation
from sgs2v2.agents.baselines import FixedRuleAgent
from sgs2v2.agents.mcts.agent import InformationSetMCTSAgent
from sgs2v2.agents.rollout.agent import BeliefRolloutAgent
from sgs2v2.inference.belief_sampling import sample_hidden_hands
from sgs2v2.inference.private_card_knowledge import known_cards_by_seat


def setup_game(hands=None, hp=None, judgments=None, deck_prefix=None):
    game = Game(31, ruleset='v0.3')
    hands = hands or {}
    hp = hp or {}
    judgments = judgments or {}
    all_cards = list(game.physical_inventory)
    used = set()

    def take(kind):
        card = next(card for card in all_cards if card.card_id not in used and card.kind == kind)
        used.add(card.card_id)
        return card

    for player in game.players:
        player['hand'] = [take(kind) for kind in hands.get(player['seat'], [])]
        player['hp'] = hp.get(player['seat'], 4)
        player['alive'] = True
        player['equipment'] = dict.fromkeys(player['equipment'])
        player['judgment_area'] = [take(kind) for kind in judgments.get(player['seat'], [])]
    remaining = [card for card in all_cards if card.card_id not in used]
    if deck_prefix:
        prefix = []
        for kind, suit, rank in deck_prefix:
            card = next(card for card in remaining if card.kind == kind and card.suit == suit and card.rank == rank)
            remaining.remove(card)
            prefix.append(card)
        game.deck = list(reversed(prefix)) + remaining
    else:
        game.deck = remaining
    game.discard_pile = []
    game.resolving = []
    game.public_pool = []
    game.log = []
    game.turn_count = 1
    game.current = 0
    game.phase = PLAY
    game.active_uses = 0
    game.kills_used = 0
    game.pending = None
    game.effect = None
    game.terminal = False
    game.winner = None
    game.skip_draw = False
    game.skip_play = False
    game._turn_context = None
    game._kill_attacker = 0
    return game


class PhysicalCardsTests(unittest.TestCase):
    def assert_conserved(self, game):
        self.assertEqual(game.card_conservation(), Counter(PHYSICAL_CARD_COUNTS))

    def test_v03_has_79_unique_physical_cards_and_keeps_old_rulesets(self):
        game = Game(4, ruleset='v0.3')
        self.assertEqual(sum(PHYSICAL_CARD_COUNTS.values()), 79)
        self.assertEqual(len(game.physical_inventory), 79)
        self.assertEqual(len({c.card_id for c in game.physical_inventory}), 79)
        self.assertTrue(all(c.suit in ('spade', 'heart', 'club', 'diamond') for c in game.deck))
        self.assertTrue(all(1 <= c.rank <= 13 for c in game.deck))
        self.assert_conserved(game)
        self.assertEqual(sum(Game(4, ruleset='v0.2').card_counts.values()), 73)
        self.assertEqual(sum(Game(4, ruleset='v0.1').card_counts.values()), 64)

    def test_identity_survives_deepcopy_actions_equipment_and_json_observation(self):
        self.assertEqual(build_physical_deck(), build_physical_deck())
        game = setup_game({0: ['weapon', 'kill']})
        weapon = next(c for c in game.players[0]['hand'] if c.kind == 'weapon')
        game.step({'type': 'equip', 'card': 'weapon', 'slot': 'weapon'})
        self.assertEqual(game.players[0]['equipment']['weapon'].card_id, weapon.card_id)
        self.assert_conserved(game)
        observation = game.observe(game.current)
        json.dumps(observation)
        self.assertEqual(observation['players'][1]['hand'], None)
        self.assertEqual(observation['hand_details'][0]['card_id'], next(
            c.card_id for c in game.players[0]['hand'] if c.kind == 'kill'))

    def test_physical_kill_is_a_legal_duel_response(self):
        game = setup_game(hands={0: ['duel', 'kill'], 1: ['kill']})
        game.step({'type': 'use_duel', 'target': 1})
        self.assertEqual((game.current, game.phase, game.players[1]['hp']), (1, 'respond_kill', 4))
        game.step({'type': 'play_response_kill'})
        self.assertEqual((game.current, game.phase), (0, 'respond_kill'))
        game.step({'type': 'play_response_kill'})
        self.assertEqual(game.players[1]['hp'], 3)
        self.assertEqual(game.kills_used, 0)
        self.assert_conserved(game)

    def test_savage_assault_accepts_physical_kill_and_continues_in_seat_order(self):
        game = setup_game(hands={0: ['savage_assault', 'weapon'], 1: ['kill'], 3: ['kill']})
        game.step({'type': 'use_savage_assault'})
        self.assertEqual((game.current, game.phase), (1, 'respond_kill'))
        game.step({'type': 'play_response_kill'})
        self.assertEqual((game.current, game.phase), (3, 'respond_kill'))
        game.step({'type': 'pass'})
        self.assertEqual([p['hp'] for p in game.players], [4, 4, 3, 3])
        self.assertEqual((game.current, game.phase), (0, PLAY))
        self.assert_conserved(game)

    def test_delayed_card_enters_public_judgment_area_and_is_not_replaced(self):
        game = setup_game({0: ['indulgence', 'indulgence']})
        legal = {'type': 'use_indulgence', 'target': 1}
        self.assertIn(legal, game.legal_actions())
        game.step(legal)
        self.assertEqual(len(game.players[1]['judgment_area']), 1)
        self.assertNotIn(legal, game.legal_actions())
        info = game.observe(0)['judgment_areas']['1'][0]
        self.assertEqual(info['kind'], 'indulgence')
        self.assert_conserved(game)

    def test_indulgence_nonheart_skips_play_heart_does_not(self):
        for suit, skip in (('spade', True), ('heart', False)):
            game = setup_game(judgments={0: ['indulgence']})
            judgment = next(c for c in game.deck if c.suit == suit)
            game.deck.remove(judgment)
            game.deck.append(judgment)
            game._begin_turn(0, first_turn=True)
            self.assertEqual(game.skip_play, skip)
            self.assertEqual(game.phase, 'discard' if skip else PLAY)
            self.assertFalse(game.players[0]['judgment_area'])
            self.assert_conserved(game)

    def test_supply_shortage_nonclub_skips_draw_club_does_not(self):
        for suit, skip in (('heart', True), ('club', False)):
            game = setup_game(judgments={0: ['supply_shortage']})
            judgment = next(c for c in game.deck if c.suit == suit)
            game.deck.remove(judgment)
            game.deck.append(judgment)
            before = len(game.players[0]['hand'])
            game._begin_turn(0, first_turn=False)
            self.assertEqual(game.skip_draw, skip)
            self.assertEqual(len(game.players[0]['hand']) - before, 0 if skip else 2)
            self.assert_conserved(game)

    def test_lightning_hit_and_nonhit_transfer(self):
        game = setup_game(judgments={0: ['lightning']}, hp={0: 4})
        hit = next(c for c in game.deck if c.suit == 'spade' and 2 <= c.rank <= 9)
        game.deck.remove(hit)
        game.deck.append(hit)
        game._begin_turn(0, first_turn=False)
        self.assertEqual(game.players[0]['hp'], 1)
        self.assertFalse(game.players[0]['judgment_area'])
        self.assertTrue(any(e['kind'] == 'judgment' and e['hit'] for e in game.log))
        self.assert_conserved(game)

        game = setup_game(judgments={0: ['lightning']})
        miss = next(c for c in game.deck if not (c.suit == 'spade' and 2 <= c.rank <= 9))
        game.deck.remove(miss)
        game.deck.append(miss)
        game._begin_turn(0, first_turn=False)
        self.assertEqual(game.players[1]['judgment_area'][0].kind, 'lightning')
        self.assertEqual(game.players[0]['hp'], 4)
        self.assert_conserved(game)

    def test_lightning_dying_rescue_continues_turn_start(self):
        game = setup_game({0: ['peach'], 3: ['peach']}, hp={0: 2}, judgments={0: ['lightning']})
        hit = next(c for c in game.deck if c.suit == 'spade' and 2 <= c.rank <= 9)
        game.deck.remove(hit)
        game.deck.append(hit)
        game._begin_turn(0, first_turn=False)
        self.assertEqual(game.phase, 'dying_self')
        game.step({'type': 'play_rescue_peach'})
        self.assertEqual(game.players[0]['hp'], 1)
        self.assertEqual(game.current, 0)
        self.assertEqual(game.phase, PLAY)
        self.assertEqual(len(game.players[0]['hand']), 2)
        self.assert_conserved(game)

    def test_physical_world_reconstruction_preserves_ids_and_legal_actions(self):
        game = Game(91, ruleset='v0.3')
        obs = game.observe(game.current)
        sizes = {p['seat']: p['hand_count'] for p in obs['players'] if p['seat'] != game.current}
        samples = sample_hidden_hands(visible_unseen_counts(obs), sizes,
            known_cards_by_seat(obs['log'], game.current), samples=1, seed=8)[0]
        world = complete_observation(obs, samples, 7)
        self.assertEqual(world.legal_actions(), game.legal_actions())
        self.assertEqual(world.card_conservation(), game.card_conservation())
        self.assertEqual({c.card_id for c in world.physical_inventory},
                         {c.card_id for c in game.physical_inventory})

    def test_baseline_agents_support_delayed_cards(self):
        game = setup_game({0: ['indulgence', 'supply_shortage', 'lightning']})
        for agent in (FixedRuleAgent(), HeuristicAgent()):
            action = agent.choose_action(game.observe(0))
            self.assertIn(action, game.legal_actions())
        self.assert_conserved(game)

    def test_search_rollout_and_mcts_can_choose_in_v03(self):
        game = Game(23, ruleset='v0.3')
        obs = game.observe(game.current)
        agents = (
            BeliefSearchAgent(depth=1, samples=1, seed=4),
            InformationSetMCTSAgent(budget=12, horizon=6, seed=4),
            BeliefRolloutAgent(samples=1, seed=4, decision_cap=500),
        )
        for agent in agents:
            action = (agent.choose_action(game, game.current)
                      if isinstance(agent, BeliefRolloutAgent)
                      else agent.choose_action(obs))
            self.assertIn(action, game.legal_actions())
        self.assert_conserved(game)

    def test_final_deck_matches_frozen_published_manifest(self):
        path = Path(__file__).resolve().parents[2] / 'docs/rules/v0.3_card_manifest.json'
        manifest = json.loads(path.read_text(encoding='utf-8'))
        self.assertEqual(manifest['card_counts'], PHYSICAL_CARD_COUNTS)
        self.assertEqual(manifest['kind_total'], len(PHYSICAL_CARD_COUNTS))
        self.assertEqual(manifest['card_total'], sum(PHYSICAL_CARD_COUNTS.values()))
        self.assertEqual(manifest['cards'], [c.info() for c in build_physical_deck()])
        for seed in (0, 27, 530):
            game = Game(seed, ruleset='v0.3')
            self.assertEqual(manifest['cards'], [c.info() for c in game.physical_inventory])

    def test_hidden_hand_and_deck_permutations_do_not_change_observation(self):
        game = Game(23, ruleset='v0.3')
        before = game.observe(0)
        game.players[1]['hand'], game.players[2]['hand'] = (
            game.players[2]['hand'], game.players[1]['hand'])
        game.deck.reverse()
        self.assertEqual(before, game.observe(0))
        self.assert_conserved(game)

    def test_judgment_reshuffles_without_duplicating_physical_cards(self):
        game = setup_game({0: ['draw2']}, judgments={0: ['indulgence']})
        game.discard_pile, game.deck = game.deck, []
        game._begin_turn(0, first_turn=True)
        self.assertTrue(any(e['kind'] == 'reshuffle' for e in game.log))
        self.assertTrue(any(e['kind'] == 'judgment' for e in game.log))
        self.assertFalse(game.players[0]['judgment_area'])
        self.assert_conserved(game)

    def test_empty_draw_and_discard_piles_postpone_judgment(self):
        game = setup_game({0: ['draw2']}, judgments={0: ['indulgence', 'supply_shortage']})
        game.players[1]['hand'].extend(game.deck)
        game.deck = []
        before = list(game.players[0]['judgment_area'])
        game._begin_turn(0, first_turn=True)
        self.assertEqual(game.players[0]['judgment_area'], before)
        self.assertFalse(game.skip_draw)
        self.assertFalse(game.skip_play)
        self.assertEqual(game.phase, PLAY)
        self.assertTrue(any(e['kind'] == 'judgment_unresolved' for e in game.log))
        self.assert_conserved(game)

    def test_lightning_death_discards_remaining_judgments(self):
        game = setup_game(hp={0: 1}, judgments={0: ['lightning', 'indulgence']})
        hit = next(c for c in game.deck if c.suit == 'spade' and 2 <= c.rank <= 9)
        game.deck.remove(hit)
        game.deck.append(hit)
        game._begin_turn(0, first_turn=False)
        self.assertFalse(game.players[0]['alive'])
        self.assertFalse(game.players[0]['judgment_area'])
        self.assertGreaterEqual(game.turn_count, 2)
        self.assert_conserved(game)

    def test_ally_can_rescue_lightning_victim_in_reconstructed_world(self):
        game = setup_game({3: ['peach']}, hp={0: 1}, judgments={0: ['lightning']})
        hit = next(c for c in game.deck if c.suit == 'spade' and 2 <= c.rank <= 9)
        game.deck.remove(hit)
        game.deck.append(hit)
        game._begin_turn(0, first_turn=False)
        self.assertEqual(game.phase, 'dying_ally')
        self.assertEqual(game.current, 3)
        obs = game.observe(3)
        sizes = {p['seat']: p['hand_count'] for p in obs['players'] if p['seat'] != 3}
        sampled = sample_hidden_hands(visible_unseen_counts(obs), sizes,
            known_cards_by_seat(obs['log'], 3), samples=1, seed=10)[0]
        sim = complete_observation(obs, sampled, 10)
        self.assertEqual(game.legal_actions(), sim.legal_actions())
        for world in (game, sim):
            world.step({'type': 'play_rescue_peach'})
            self.assertEqual(world.players[0]['hp'], 1)
            self.assertTrue(world.players[0]['alive'])
            self.assertIsNone(world._turn_context)
            self.assert_conserved(world)

    def test_grace_reveal_keeps_exact_public_card_details(self):
        game = setup_game({0: ['amazing_grace']})
        game.step({'type': 'use_amazing_grace'})
        event = next(e for e in game.log if e['kind'] == 'grace_reveal')
        self.assertEqual(event['cards_details'], [c.info() for c in game.public_pool])
        self.assertTrue(all(info['card_id'] for info in event['cards_details']))
        self.assertEqual(event['cards'], [c.kind for c in game.public_pool])
        json.dumps(game.observe(game.current))
        self.assert_conserved(game)

    def test_discard_keeps_physical_card_identity(self):
        game = setup_game({0: ['kill', 'dodge', 'peach', 'draw2']}, hp={0: 1})
        game.phase = 'discard'
        cards = game.legal_actions()[0]['cards']
        game.step({'type': 'discard', 'cards': cards})
        self.assertTrue(all(isinstance(card, PhysicalCard) for card in game.discard_pile))
        self.assertEqual(len({card.card_id for card in game.discard_pile}), len(game.discard_pile))
        self.assert_conserved(game)

    def test_duel_and_savage_assault_prompt_physical_kill_response(self):
        game = setup_game({0: ['duel'], 1: ['kill']})
        game.step({'type': 'use_duel', 'target': 1})
        self.assertEqual(game.phase, 'respond_kill')
        self.assertEqual(game.current, 1)
        self.assertIn({'type': 'play_response_kill'}, game.legal_actions())
        game.step({'type': 'play_response_kill'})
        # Seat 0 has no Kill to reply, so seat 0 takes 1 damage.
        self.assertEqual(game.players[0]['hp'], 3)
        self.assertEqual(game.players[1]['hp'], 4)
        self.assert_conserved(game)

        game2 = setup_game({0: ['savage_assault'], 1: ['kill'], 2: [], 3: []})
        game2.step({'type': 'use_savage_assault'})
        self.assertEqual(game2.phase, 'respond_kill')
        self.assertEqual(game2.current, 1)
        game2.step({'type': 'play_response_kill'})
        self.assertEqual(game2.players[1]['hp'], 4)
        self.assertEqual(game2.players[2]['hp'], 3)
        self.assertEqual(game2.players[3]['hp'], 3)
        self.assert_conserved(game2)


if __name__ == '__main__':
    unittest.main()
