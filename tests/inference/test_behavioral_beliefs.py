"""Unit tests for exact deductive behavioral belief inference."""
from collections import Counter
import unittest

from sgs2v2.engine import Game, card_kind_counts
from sgs2v2.agents.probability.agent import visible_unseen_counts
from sgs2v2.inference.behavioral_beliefs import (
    deductive_slot_caps,
    estimate_deductive_beliefs,
    sample_hidden_hands_deductive,
)
from sgs2v2.inference.private_card_knowledge import known_cards_by_seat


class BehavioralBeliefTests(unittest.TestCase):
    def test_no_dodge_sets_zero_probability_until_new_draw(self):
        log = [
            {"kind": "no_dodge", "seat": 1},
        ]
        caps = deductive_slot_caps(log, viewer=0)
        self.assertEqual(caps[1]["dodge"], 0)
        unseen = {"kill": 10, "dodge": 6, "peach": 4}
        hand_sizes = {1: 3, 2: 3, 3: 3}
        beliefs = estimate_deductive_beliefs(
            unseen, hand_sizes, {}, caps, (1, 2, 3), ("kill", "dodge", "peach")
        )
        self.assertEqual(beliefs[1]["dodge"], 0.0)
        # Because seat 1 cannot hold dodge, seat 2's probability rises above naive prior.
        naive = estimate_deductive_beliefs(
            unseen, hand_sizes, {}, {}, (1, 2, 3), ("kill", "dodge", "peach")
        )
        self.assertGreater(beliefs[2]["dodge"], naive[2]["dodge"])

        # After seat 1 draws 1 new card, at most 1 unknown slot can be dodge.
        log.append({"kind": "draw", "seat": 1, "count": 1})
        caps2 = deductive_slot_caps(log, viewer=0)
        self.assertEqual(caps2[1]["dodge"], 1)
        beliefs2 = estimate_deductive_beliefs(
            unseen, {1: 4, 2: 3, 3: 3}, {}, caps2, (1, 2, 3), ("dodge",)
        )
        self.assertGreater(beliefs2[1]["dodge"], 0.0)
        self.assertLess(beliefs2[1]["dodge"], naive[2]["dodge"])

    def test_unrescued_death_excludes_peach_on_living_ally(self):
        log = [
            {"kind": "damage", "source": 0, "target": 1, "amount": 1, "hp": 0},
            {"kind": "death", "seat": 1, "revealed": []},
        ]
        caps = deductive_slot_caps(log, viewer=0)
        # Seat 2 is seat 1's ally and did not decline rescue -> guaranteed 0 peach.
        self.assertEqual(caps[2]["peach"], 0)

        # If ally explicitly declined rescue, do not exclude peach.
        log_declined = [
            {"kind": "damage", "source": 0, "target": 1, "amount": 1, "hp": 0},
            {"kind": "decline_rescue", "seat": 2, "victim": 1},
            {"kind": "death", "seat": 1, "revealed": []},
        ]
        caps_declined = deductive_slot_caps(log_declined, viewer=0)
        self.assertNotIn("peach", caps_declined.get(2, {}))

    def test_deductive_sampling_respects_zero_caps_and_conservation(self):
        unseen = {"kill": 8, "dodge": 6, "peach": 4, "draw2": 2}
        hand_sizes = {1: 4, 2: 4, 3: 4}
        caps = {1: {"dodge": 0, "kill": 1}, 2: {"peach": 0}}
        samples = sample_hidden_hands_deductive(unseen, hand_sizes, {}, caps, samples=20, seed=7)
        for sample in samples:
            self.assertEqual(sample[1].get("dodge", 0), 0)
            self.assertLessEqual(sample[1].get("kill", 0), 1)
            self.assertEqual(sample[2].get("peach", 0), 0)
            for seat, size in hand_sizes.items():
                self.assertEqual(sum(sample[seat].values()), size)
            used = Counter()
            for h in sample.values():
                used.update(h)
            for c, n in used.items():
                self.assertLessEqual(n, unseen[c])

    def test_zero_contradictions_over_random_v03_games(self):
        for seed in range(300, 315):
            g = Game(seed, ruleset="v0.3")
            while not g.terminal:
                seat = g.current
                obs = g.observe(seat)
                known = known_cards_by_seat(obs["log"], seat)
                caps = deductive_slot_caps(obs["log"], seat, tuple(obs["card_counts"]))
                for other, scaps in caps.items():
                    if not g.players[other]["alive"]:
                        continue
                    actual_unknown = card_kind_counts(g.players[other]["hand"]) - Counter(known.get(other, {}))
                    u_slots = len(g.players[other]["hand"]) - sum(known.get(other, {}).values())
                    for c, cap in scaps.items():
                        if cap < u_slots:
                            self.assertLessEqual(actual_unknown[c], cap)
                g.step(g.policy_rng.choice(obs["legal_actions"]), return_obs=False)


if __name__ == "__main__":
    unittest.main()
