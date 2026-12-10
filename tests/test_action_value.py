import unittest
from sgs2v2.action_value import response_probability, expected_action_value, rank_binary_response_actions


class ActionValueTests(unittest.TestCase):
    def test_possession_and_willingness_are_separate(self):
        self.assertAlmostEqual(response_probability(.6, .5), .3)
        self.assertEqual(response_probability(1, 0), 0)

    def test_expected_values_and_ranking(self):
        ranked = rank_binary_response_actions([
            {"id": "risky", "value_if_response": -4, "value_if_no_response": 8},
            {"id": "safe", "value_if_response": 0, "value_if_no_response": 3}],
            {"risky": .2, "safe": .1})
        self.assertEqual([x["id"] for x in ranked], ["risky", "safe"])
        self.assertAlmostEqual(ranked[0]["expected_value"], 5.6)
        self.assertEqual(expected_action_value(0, 7, 2), 2)

    def test_probability_validation(self):
        with self.assertRaises(ValueError): response_probability(1.1, .5)
        with self.assertRaises(ValueError): expected_action_value(-.1, 0, 1)


if __name__ == "__main__": unittest.main()
