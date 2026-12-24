from itertools import combinations
import math
import random
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from sgs2v2.agents.probability.agent import HeuristicAgent
from sgs2v2.agents.probability.physical_agent import PhysicalProbabilityAgent
from sgs2v2.agents.probability.tuned_fixed import TunableDelayedScorer
from sgs2v2.agents.probability.tactical_tuned_fixed import TacticalScoreParams, TacticalTunableScorer
from sgs2v2.agents.probability.structured_fixed import StructuralParams, StructuredProbabilityFixedAgent
from sgs2v2.agents.rollout.agent import BeliefRolloutAgent
from sgs2v2.agents.search.agent import HAND_WEIGHTS, complete_observation, evaluate_state
from sgs2v2.engine import DISCARD, Game, card_kind, card_kind_counts
from sgs2v2.inference.private_card_knowledge import known_cards_by_seat
from sgs2v2.inference.physical_beliefs import sample_physical_beliefs
from sgs2v2.physical import known_physical_cards_by_seat, sample_physical_world
from tests.engine.test_physical_cards import setup_game

RULESETS = ('v0.1', 'v0.2', 'v0.3')


def position(ruleset, hand):
    if ruleset == 'v0.3':
        return setup_game(hands={0: hand})
    game = Game(31, ruleset=ruleset)
    game.deck = game._make_deck()
    game.log.clear()
    for player in game.players:
        player['hand'] = list(hand) if player['seat'] == 0 else []
        for card in player['hand']:
            game.deck.remove(card)
    return game


def steal_weapon(game):
    weapon = next(c for c in game.deck if card_kind(c) == 'weapon')
    game.deck.remove(weapon)
    game.players[1]['equipment']['weapon'] = weapon
    game.step(next(a for a in game.legal_actions() if a['type'] == 'use_steal' and a['choice'] == 'weapon'))
    return weapon


class ImplementationRegressions(unittest.TestCase):
    def test_reconstructed_world_does_not_put_publicly_acquired_weapon_before_old_copy(self):
        game = setup_game(hands={0: ['weapon', 'steal']})
        older = game.players[0]['hand'][0]
        newer = steal_weapon(game)
        game.current = 2
        obs = game.observe(2)
        hand_counts = {0: {'weapon': 2}}
        # The exact older identity is not known. Find a sample where it matches.
        for seed in range(100):
            sample = complete_observation(obs, hand_counts, seed)
            held = sample.players[0]['hand']
            self.assertEqual(held[-1], newer)
            if older in held:
                sample.current = game.current = 0
                equip = next(a for a in sample.legal_actions() if a['type'] == 'equip')
                game.step(equip)
                sample.step(equip)
                self.assertEqual(sample.players[0]['equipment']['weapon'], older)
                self.assertEqual(sample.players[0]['equipment'], game.players[0]['equipment'])
                break
        else:
            self.fail('No matching physical identity sampled')

    def test_reconstructed_order_can_put_later_draw_after_public_acquisition(self):
        game = setup_game(hands={0: ['steal']})
        known = steal_weapon(game)
        weapon = next(c for c in game.deck if c.kind == 'weapon')
        game.deck.remove(weapon)
        game.deck.append(weapon)
        game._draw_cards(0, 1)
        obs = game.observe(2)
        for seed in range(15):
            world = sample_physical_world(obs, {0: {'weapon': 2}}, seed)
            self.assertEqual(world['hands'][0][0], known)
        self.assertEqual(sample_physical_world(game.observe(0), {}, 13)['hands'][0], [known, weapon])

    def test_unknown_order_is_sampled_between_exact_acquisitions(self):
        game = setup_game(hands={0: ['weapon', 'steal', 'steal']})
        first = steal_weapon(game)
        game._draw_cards(0, 1)
        second = steal_weapon(game)
        obs = game.observe(2)
        counts = {0: dict(card_kind_counts(game.players[0]['hand']))}
        first_positions = set()
        for seed in range(30):
            hand = sample_physical_world(obs, counts, seed)['hands'][0]
            self.assertEqual(hand[-1], second)
            first_positions.add(hand.index(first))
        self.assertGreater(len(first_positions), 1)

    def test_kill_rescue_benefit_requires_a_hit(self):
        game = setup_game(hands={0: ['kill']}, hp={1: 1})
        obs = game.observe(0)
        action = {'type': 'use_kill', 'target': 1}
        agent = HeuristicAgent()
        for dodge in (0., .5, 1.):
            without, with_peach = [agent.score_action(obs, action, {1: {'dodge': dodge, 'peach': p}})
                                   for p in (0., 1.)]
            self.assertAlmostEqual(with_peach - without, (1.-.92*dodge)*(.55-agent.params.kill_finish_bonus))

    def test_unavailable_judgment_never_adds_immediate_delayed_value(self):
        game = setup_game(hands={0: ['indulgence', 'supply_shortage']}, hp={1: 2})
        game.players[3]['hand'].extend(game.deck)
        game.deck = []
        obs = game.observe(0)
        physical = sample_physical_beliefs(obs, samples=2)
        self.assertEqual(physical.judgment_top, {'empty': 1.})
        for scorer in (PhysicalProbabilityAgent(), TunableDelayedScorer(),
                       TacticalTunableScorer(tactical_params=TacticalScoreParams(delayed_low_hp=.7))):
            for kind in ('indulgence', 'supply_shortage'):
                action = {'type': 'use_'+kind, 'target': 1}
                self.assertAlmostEqual(scorer.score_physical_action(obs, action, {}, physical),
                                       -scorer.card_value(kind, obs))

    def test_hand_resource_versions_only_differ_on_duplicate_types(self):
        for version in RULESETS:
            game = position(version, ['kill'])
            initial = game.card_conservation()
            evaluators = ('material', 'tactical', 'tactical_judgment', 'material_judgment')
            before_type = {e:evaluate_state(game, 0, e+'_type') for e in evaluators}
            before_count = {e:evaluate_state(game, 0, e) for e in evaluators}
            for e in evaluators:
                self.assertEqual(before_count[e], evaluate_state(game, 0, e+'_count'))
            for _ in range(2):
                idx = next(i for i, c in enumerate(game.deck) if card_kind(c) == 'kill')
                game.players[0]['hand'].append(game.deck.pop(idx))
            self.assertEqual(game.card_conservation(), initial)
            for e in evaluators:
                self.assertEqual(before_type[e], evaluate_state(game, 0, e+'_type'))
                expected = .95 * math.tanh(math.atanh(before_count[e]/.95) + 2*HAND_WEIGHTS['kill']/8)
                self.assertAlmostEqual(evaluate_state(game, 0, e), expected)

    def test_public_steal_is_tracked_until_played(self):
        for version in RULESETS:
            with self.subTest(version=version):
                game = position(version, ['steal'])
                initial = game.card_conservation()
                weapon = steal_weapon(game)
                for viewer in range(4):
                    obs = game.observe(viewer)
                    expected = {0: {'weapon': 1}} if viewer else {}
                    self.assertEqual(known_cards_by_seat(obs['log'], viewer), expected)
                    if version == 'v0.3' and viewer:
                        self.assertEqual(known_physical_cards_by_seat(obs['log'], viewer),
                                         {0: {weapon.card_id: weapon}})
                        belief = sample_physical_beliefs(obs, samples=8, seed=7)
                        for sample in belief.hand_samples:
                            world = sample_physical_world(obs, sample, seed=13)
                            self.assertIn(weapon, world['hands'][0])
                game.step(next(a for a in game.legal_actions() if a['type'] == 'equip'))
                log = game.observe(2)['log']
                self.assertEqual(known_cards_by_seat(log, 2), {})
                self.assertEqual(known_physical_cards_by_seat(log, 2), {})
                self.assertEqual(game.card_conservation(), initial)

    def test_playing_other_copy_does_not_erase_public_physical_card(self):
        game = setup_game(hands={0: ['weapon', 'steal']})
        weapon = steal_weapon(game)
        game.step(next(a for a in game.legal_actions() if a['type'] == 'equip'))
        obs = game.observe(2)
        self.assertEqual(known_cards_by_seat(obs['log'], 2), {0: {'weapon': 1}})
        self.assertEqual(known_physical_cards_by_seat(obs['log'], 2), {0: {weapon.card_id: weapon}})

    def test_third_party_drops_public_identity_after_a_hidden_steal(self):
        game = setup_game(hands={0: ['steal'], 1: ['steal']})
        weapon = steal_weapon(game)
        game.current = 1
        game.step(next(a for a in game.legal_actions() if a['type'] == 'use_steal' and a['choice'] == 'random_hand'))
        for viewer in (2, 3):
            log = game.observe(viewer)['log']
            self.assertFalse(any(e['kind'] == 'stolen_hand' for e in log))
            self.assertEqual(known_cards_by_seat(log, viewer), {})
            self.assertEqual(known_physical_cards_by_seat(log, viewer), {})
        for viewer in (0, 1):
            log = game.observe(viewer)['log']
            self.assertTrue(any(e['kind'] == 'stolen_hand' for e in log))
            self.assertEqual(known_cards_by_seat(log, viewer), {1: {'weapon': 1}} if viewer == 0 else {})
        self.assertIn(weapon, game.players[1]['hand'])

    def test_observation_log_is_detached_and_still_filtered(self):
        for version in RULESETS:
            with self.subTest(version=version):
                game = position(version, ['kill'] * 5)
                game.step({'type': 'end_play'})
                game.step(game.legal_actions()[0])
                game._event('private_probe', public=False, visible_to=[1], payload=[{'value': 7}])
                self.assertFalse(any(e['kind'] == 'private_probe' for e in game.observe(2)['log']))
                event = next(e for e in game.observe(1)['log'] if e['kind'] == 'private_probe')
                self.assertNotIn('visible_to', event)
                event['payload'][0]['value'] = 99
                self.assertEqual(game.log[-1]['payload'], [{'value': 7}])
                event = next(e for e in game.observe(1)['log'] if e['kind'] == 'discard')
                original = next(e for e in game.log if e['kind'] == 'discard')
                event['cards'].append('peach')
                self.assertEqual(original['cards'], ['kill'])
                if version == 'v0.3':
                    rank = original['card_details'][0]['rank']
                    event['card_details'][0]['rank'] = 0
                    self.assertEqual(original['card_details'][0]['rank'], rank)

    def test_discard_multisets_and_order_match_position_enumeration(self):
        rng = random.Random(32)
        for version in RULESETS:
            for _ in range(25):
                hand = rng.sample(['kill'] * 4 + ['dodge'] * 4 + ['peach'] * 4 + ['steal'] * 4,
                                  rng.randint(5, 10))
                game = position(version, hand)
                game.players[0]['hp'] = rng.randint(1, 4)
                game.phase = DISCARD
                excess = len(hand) - game.players[0]['hp']
                old = dict.fromkeys(tuple(sorted(cards)) for cards in combinations(hand, excess))
                self.assertEqual(game.legal_actions(), [{'type': 'discard', 'cards': list(c)} for c in old])
        game = position('v0.3', ['kill'] * 24)
        game.phase = DISCARD
        with patch('sgs2v2.engine.combinations', create=True, side_effect=AssertionError('position enumeration')):
            self.assertEqual(game.legal_actions(), [{'type': 'discard', 'cards': ['kill'] * 20}])

    def test_single_action_skips_sampling_without_shifting_later_seed(self):
        game = position('v0.1', [])
        agent = BeliefRolloutAgent(samples=1, seed=31, decision_cap=1)
        with patch('sgs2v2.agents.rollout.agent.sample_hidden_hands', side_effect=AssertionError('sampling')):
            self.assertEqual(agent.choose_action(game), {'type': 'end_play'})
        self.assertEqual(agent.decisions, 1)

    def test_judgment_leaf_changes_with_risk_not_actual_deck_order(self):
        for kind in ('indulgence', 'supply_shortage', 'lightning'):
            with self.subTest(kind=kind):
                game = setup_game()
                initial = game.card_conservation()
                before = {ev: evaluate_state(game, 0, ev) for ev in ('material', 'tactical')}
                card = next(c for c in game.deck if c.kind == kind)
                game.deck.remove(card)
                game.players[1]['judgment_area'].append(card)
                self.assertEqual(game.card_conservation(), initial)
                self.assertEqual({ev: evaluate_state(game, 0, ev) for ev in before}, before)
                value = evaluate_state(game, 0, 'tactical_judgment')
                self.assertGreater(value, 0)
                self.assertAlmostEqual(value, -evaluate_state(game, 1, 'tactical_judgment'))
                game.deck.reverse()
                self.assertEqual(evaluate_state(game, 0, 'tactical_judgment'), value)

    def test_one_peach_is_not_two_for_both_aoe_cards_and_scorers(self):
        for kind in ('savage_assault', 'archery_attack'):
            game = setup_game(hands={0: [kind], 1: ['peach']}, hp={1: 1, 2: 1, 3: 0})
            game.players[3]['alive'] = False
            obs, action = game.observe(0), {'type': f'use_{kind}'}

            def beliefs(second_peach):
                return SimpleNamespace(hand_samples=({1: {'peach': 1}, 2: {'peach': second_peach}},))

            for agent_type, opts in ((PhysicalProbabilityAgent, {}), (TacticalTunableScorer, {
                    'tactical_params': TacticalScoreParams(response_propensity=1.)})):
                with self.subTest(kind=kind, scorer=agent_type.__name__):
                    legacy = agent_type(joint_aoe=True, **opts)
                    self.assertAlmostEqual(legacy._score_joint_aoe(obs, action, beliefs(0)),
                                           legacy._score_joint_aoe(obs, action, beliefs(1)))
                    agent = agent_type(joint_aoe=True, ordered_aoe=True, **opts)
                    delta = agent._score_joint_aoe(obs, action, beliefs(0)) - agent._score_joint_aoe(obs, action, beliefs(1))
                    self.assertAlmostEqual(delta, agent.params.kill_finish_bonus - .55)
            agent = StructuredProbabilityFixedAgent(StructuralParams(ordered_aoe=True))
            agent.last_beliefs = beliefs(0)
            one = agent.score_action(obs, action)
            agent.last_beliefs = beliefs(1)
            self.assertAlmostEqual(one - agent.score_action(obs, action), agent.tactical_params.kill_finish_bonus - .55)
            game.step(action)
            self.assertEqual(game.current, 1)
            game.step({'type': 'play_rescue_peach'})
            self.assertTrue(game.players[1]['alive'])
            self.assertFalse(game.players[2]['alive'])
            self.assertEqual(sum(e['kind'] == 'rescue' for e in game.log), 1)

    def test_judgment_leaf_uses_discard_reshuffle_and_respects_missing_cards(self):
        game = setup_game(judgments={1: ['indulgence']})
        game.discard_pile = game.deck
        game.deck = []
        heart = next(c for c in game.discard_pile if c.suit == 'heart')
        other = next(c for c in game.discard_pile if c.suit != 'heart')
        game.players[0]['hand'] = [c for c in game.discard_pile if c not in (heart, other)]
        for available, due in ((heart, False), (other, True), (None, False)):
            discard = game.discard_pile = [available] if available else []
            game.players[1]['hand'] = [c for c in (heart, other) if c not in discard]
            self.assertEqual(evaluate_state(game, 0, 'tactical_judgment') > evaluate_state(game, 0, 'tactical'), due)

    def test_ordered_aoe_rescue_branches_only_if_both_targets_take_damage(self):
        game = setup_game(hands={0: ['savage_assault'], 1: ['kill', 'peach']}, hp={1: 1, 2: 1})
        obs, action = game.observe(0), {'type': 'use_savage_assault'}
        agent = PhysicalProbabilityAgent(joint_aoe=True, ordered_aoe=True)
        def score(second_peach):
            world = {1: {'kill': 1, 'peach': 1}, 2: {'peach': second_peach}}
            return agent._score_joint_aoe(obs, action, SimpleNamespace(hand_samples=(world,)))
        self.assertAlmostEqual(score(0) - score(1), (1. - .92) * (agent.params.kill_finish_bonus - .55))

    def test_ordered_aoe_stops_before_hitting_ally_on_terminal_branch(self):
        game = setup_game(hands={0: ['savage_assault']}, hp={1: 1, 2: 0, 3: 1})
        game.players[2]['alive'] = False
        action = {'type': 'use_savage_assault'}
        belief = SimpleNamespace(hand_samples=({},))
        agent = PhysicalProbabilityAgent(joint_aoe=True, ordered_aoe=True)
        obs = game.observe(0)
        score = agent._score_joint_aoe(obs, action, belief)
        expected = (agent.params.kill_damage + agent.params.low_hp_bonus * 3 / 4
                    + agent.params.kill_finish_bonus - agent.card_value('savage_assault', obs))
        self.assertAlmostEqual(score, expected)
        game.step(action)
        self.assertTrue(game.terminal)
        self.assertEqual(game.players[3]['hp'], 1)
