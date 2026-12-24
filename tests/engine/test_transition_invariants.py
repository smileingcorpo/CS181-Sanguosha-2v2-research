from collections import Counter
import unittest
from unittest.mock import patch

from sgs2v2.agents.baselines.fixed import FixedRuleAgent
from sgs2v2.engine import Game, card_kind_counts


class RuleTransitionTests(unittest.TestCase):
    def test_seeded_games_preserve_response_windows_and_cards(self):
        # The v0.3 engine uses physical objects while the older engines use
        # strings. Check actual card kinds at the instant a response is skipped.
        for ruleset in ('v0.1', 'v0.2', 'v0.3'):
            phases = Counter()
            for seed in range(61200, 61206):
                with self.subTest(ruleset=ruleset, seed=seed):
                    game = Game(seed, ruleset=ruleset)
                    initial = game.card_conservation()
                    emit = game._event

                    def inspect(event, *args, **fields):
                        absent = {'no_response_kill': 'kill', 'no_dodge': 'dodge'}.get(event)
                        if absent:
                            hand = game.players[fields['seat']]['hand']
                            self.assertEqual(card_kind_counts(hand)[absent], 0)
                        return emit(event, *args, **fields)

                    fixed = FixedRuleAgent()
                    with patch.object(game, '_event', side_effect=inspect):
                        for _ in range(2500):
                            if game.terminal:
                                break
                            seat = game.current
                            obs = game.observe(seat)
                            actions = obs['legal_actions']
                            self.assertTrue(game.players[seat]['alive'])
                            self.assertTrue(actions)
                            self.assertTrue(all(p['hand'] is None for p in obs['players'] if p['seat'] != seat))
                            if game.phase in ('respond_kill', 'respond_dodge'):
                                expected = 'play_response_kill' if game.phase == 'respond_kill' else 'play_dodge'
                                self.assertEqual({a['type'] for a in actions}, {expected, 'pass'})
                            phases[game.phase] += 1
                            action = (fixed.choose_action(obs) if obs['team'] == seed % 2
                                      else game.policy_rng.choice(actions))
                            game.step(action)
                            self.assertEqual(game.card_conservation(), initial)
                        else:
                            self.fail('No terminal within the decision budget')
                    self.assertFalse(game.legal_actions())
                    if game.winner is None:
                        self.assertEqual(game.turn_count, 200)
                    else:
                        self.assertEqual({p['team'] for p in game.players if p['alive']}, {game.winner})
            self.assertGreater(phases['respond_dodge'], 0)
            if ruleset != 'v0.1':
                self.assertGreater(phases['respond_kill'], 0)
