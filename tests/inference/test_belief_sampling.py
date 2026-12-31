import math
import unittest
from sgs2v2.inference.belief_sampling import (
    map_hidden_hands, sample_hidden_hands, estimate_event_probability,
)


class BeliefSamplingTests(unittest.TestCase):
    def test_known_cards_fixed_and_conservation(self):
        samples = sample_hidden_hands(
            {"dodge": 3, "peach": 2, "kill": 5}, {1: 2, 2: 2},
            {1: {"peach": 1}}, samples=100, seed=7)
        for hand in samples:
            self.assertGreaterEqual(hand[1]["peach"], 1)
            self.assertEqual(sum(hand[1].values()), 2)
            self.assertEqual(sum(hand[2].values()), 2)
            self.assertLessEqual(hand[1].get("dodge", 0) + hand[2].get("dodge", 0), 3)

    def test_seed_reproducibility_and_known_singleton(self):
        args = ({"dodge": 1, "kill": 2}, {3: 1}, {})
        self.assertEqual(sample_hidden_hands(*args, samples=20, seed=4),
                         sample_hidden_hands(*args, samples=20, seed=4))
        self.assertTrue(all(h[3].get("dodge", 0) == 1 for h in sample_hidden_hands(
            {"dodge": 1}, {3: 1}, {}, samples=10, seed=1)))

    def test_invalid_posterior_rejected(self):
        with self.assertRaises(ValueError):
            sample_hidden_hands({"dodge": 1}, {1: 2}, {}, seed=1)
        with self.assertRaises(ValueError):
            sample_hidden_hands({"dodge": 1}, {1: 1}, {1: {"peach": 1}}, seed=1)

    def test_joint_events_preserve_without_replacement_correlation(self):
        draws = sample_hidden_hands({"dodge": 1, "kill": 1}, {1: 1, 2: 1}, {},
                                    samples=5000, seed=12)
        both = estimate_event_probability(draws, lambda h: h[1].get("dodge", 0) and h[2].get("dodge", 0))
        either = estimate_event_probability(draws, lambda h: h[1].get("dodge", 0) or h[2].get("dodge", 0))
        # With one dodge shared by two one-card hands, both cannot hold it;
        # multiplying the two 0.5 marginals as if independent would be wrong.
        self.assertEqual(both["probability"], 0.0)
        self.assertAlmostEqual(either["probability"], 1.0)

    def test_exact_map_is_a_valid_joint_mode_and_respects_known_cards(self):
        pool = {"a": 3, "b": 2, "c": 1}
        sizes = {1: 2, 2: 1}
        known = {1: {"c": 1}}
        result = map_hidden_hands(pool, sizes, known)
        self.assertEqual(sum(result[1].values()), 2)
        self.assertEqual(sum(result[2].values()), 1)
        self.assertEqual(result[1].get("c"), 1)
        for card in pool:
            self.assertLessEqual(sum(hand.get(card, 0) for hand in result.values()), pool[card])

        # Exhaustively verify the returned count allocation has maximum
        # posterior mass for this small exchangeable-card problem.
        residual = {"a": 3, "b": 2}
        candidates = []
        for a1 in range(3):
            for b1 in range(3):
                if a1 + b1 != 1:
                    continue
                for a2 in range(4):
                    for b2 in range(3):
                        if a2 + b2 != 1:
                            continue
                        if a1 + a2 > residual["a"] or b1 + b2 > residual["b"]:
                            continue
                        deck_a, deck_b = 3-a1-a2, 2-b1-b2
                        log_mass = -(math.lgamma(a1+1)+math.lgamma(a2+1)+math.lgamma(deck_a+1)
                                     + math.lgamma(b1+1)+math.lgamma(b2+1)+math.lgamma(deck_b+1))
                        candidates.append(log_mass)
        selected = result[1].get("a", 0), result[2].get("a", 0)
        b1 = result[1].get("b", 0); b2 = result[2].get("b", 0)
        selected_mass = -(math.lgamma(selected[0]+1)+math.lgamma(selected[1]+1)
                          +math.lgamma(3-selected[0]-selected[1]+1)
                          +math.lgamma(b1+1)+math.lgamma(b2+1)
                          +math.lgamma(2-b1-b2+1))
        self.assertAlmostEqual(selected_mass, max(candidates))

    def test_map_is_deterministic_and_rejects_inconsistent_constraints(self):
        args = ({"dodge": 2, "kill": 2}, {1: 1, 2: 1}, {1: {"dodge": 1}})
        self.assertEqual(map_hidden_hands(*args), map_hidden_hands(*args))
        with self.assertRaises(ValueError):
            map_hidden_hands({"dodge": 1}, {1: 1}, {1: {"kill": 1}})

    def test_event_estimator_bounds_and_counts(self):
        samples = [{1: {"dodge": 1}}, {1: {"kill": 1}}]
        out = estimate_event_probability(samples, lambda h: h[1].get("dodge", 0) > 0)
        self.assertEqual((out["hits"], out["samples"], out["probability"]), (1, 2, .5))
        self.assertLessEqual(out["ci95_low"], .5)
        self.assertGreaterEqual(out["ci95_high"], .5)


if __name__ == "__main__":
    unittest.main()
