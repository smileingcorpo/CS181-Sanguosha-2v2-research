import unittest
from sgs2v2.inference.private_card_knowledge import known_cards_by_seat, condition_hypergeometric_belief


class PrivateCardKnowledgeTests(unittest.TestCase):
    def test_target_knows_exact_card_opponent_stole_from_them(self):
        log = [
            {"kind": "card_played", "seat": 2, "card": "steal"},
            {"kind": "steal_attempt", "source": 2, "target": 1, "choice": "random_hand"},
            {"kind": "stolen_hand", "source": 2, "target": 1, "card": "dodge"},
        ]
        self.assertEqual(known_cards_by_seat(log, viewer=1), {2: {"dodge": 1}})
        # The source now has it in their own hand, so it is not hidden from them.
        self.assertEqual(known_cards_by_seat(log, viewer=2), {})

    def test_playing_or_discarding_known_copy_retires_knowledge(self):
        log = [
            {"kind": "stolen_hand", "source": 2, "target": 1, "card": "dodge"},
            {"kind": "card_played", "seat": 2, "card": "dodge"},
        ]
        self.assertEqual(known_cards_by_seat(log, viewer=1), {})
        log = [
            {"kind": "stolen_hand", "source": 2, "target": 1, "card": "peach"},
            {"kind": "discard", "seat": 2, "cards": ["peach"]},
        ]
        self.assertEqual(known_cards_by_seat(log, viewer=1), {})

    def test_unobserved_random_transfer_invalidates_target_exact_cards(self):
        log = [
            {"kind": "stolen_hand", "source": 2, "target": 1, "card": "dodge"},
            {"kind": "steal_attempt", "source": 0, "target": 2, "choice": "random_hand"},
        ]
        self.assertEqual(known_cards_by_seat(log, viewer=1), {})

    def test_conditioned_probability_uses_known_cards_and_remaining_slots(self):
        unseen = {"dodge": 3, "peach": 2, "kill": 5}
        sizes = {1: 3, 2: 2, 3: 1}
        known = {1: {"peach": 1}, 2: {"dodge": 1}}
        # A known dodge in seat 2 makes its dodge probability certain.
        self.assertEqual(condition_hypergeometric_belief(unseen, sizes, known, 2, "dodge"), 1.0)
        # For seat 1: known peach is guaranteed; its two remaining unknown cards
        # are sampled from 8 residual cards containing 2 peaches.
        self.assertAlmostEqual(condition_hypergeometric_belief(unseen, sizes, known, 1, "peach"), 1.0)
        # The known dodge in seat 2 is removed from both the unseen pool and the
        # target card count, leaving 2 dodges among 9 cards for a 2-card hand.
        self.assertAlmostEqual(condition_hypergeometric_belief(unseen, sizes, known, 1, "dodge"), 1 - (6/8)*(5/7))


if __name__ == "__main__":
    unittest.main()
