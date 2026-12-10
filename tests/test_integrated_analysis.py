import unittest
from experiments.analyze_belief_state import analyze


class IntegratedAnalysisTests(unittest.TestCase):
    def test_integrates_exact_mc_and_transparent_action_ranking(self):
        spec = {
            "unseen_counts": {"dodge": 2, "peach": 1, "kill": 3},
            "hand_sizes": {"1": 2, "2": 1},
            "known_by_seat": {"1": {"peach": 1}}, "target_seats": [1, 2],
            "candidates": [
                {"id": "a", "target_seat": 2, "response_card": "dodge",
                 "value_if_response": -2, "value_if_no_response": 5},
                {"id": "b", "target_seat": 2, "response_card": "peach",
                 "value_if_response": 0, "value_if_no_response": 1}],
            "p_uses_if_holding": {"a": .5, "b": .8}}
        result = analyze(spec, samples=20000, seed=9)
        self.assertEqual(result["exact_marginals"]["1"]["peach"], 1.0)
        for seat in ("1", "2"):
            for card in ("dodge", "peach"):
                estimate = result["monte_carlo_marginals"][seat][card]["probability"]
                exact = result["exact_marginals"][seat][card]
                self.assertLess(abs(estimate-exact), .025)
        self.assertIn("ranked_candidates", result)

    def test_rejects_audit_input(self):
        with self.assertRaises(ValueError): analyze({"hidden_opponent_hands": []})

if __name__ == "__main__": unittest.main()
