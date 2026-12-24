import json
import tempfile
import unittest
from pathlib import Path

from sgs2v2.inference.probability_inference import (
    apply_platt,
    estimate_hand_beliefs,
    load_calibrator,
    probability_at_least_one,
    estimate_hand_beliefs_with_knowledge,
)


class ProbabilityInferenceTests(unittest.TestCase):
    def test_hypergeometric_edges_and_known_value(self):
        self.assertEqual(probability_at_least_one(10, 0, 3), 0.0)
        self.assertEqual(probability_at_least_one(10, 4, 0), 0.0)
        self.assertEqual(probability_at_least_one(5, 4, 2), 1.0)
        self.assertAlmostEqual(probability_at_least_one(10, 2, 1), 0.2)
        self.assertAlmostEqual(probability_at_least_one(10, 2, 2), 1 - (8/10)*(7/9))

    def test_estimates_only_requested_hidden_hand_cards(self):
        beliefs = estimate_hand_beliefs({"dodge": 4, "peach": 2, "kill": 14}, 3)
        total = 20
        self.assertEqual(set(beliefs), {"dodge", "peach"})
        self.assertAlmostEqual(beliefs["dodge"], 1 - (16/20)*(15/19)*(14/18))
        self.assertAlmostEqual(beliefs["peach"], 1 - (18/20)*(17/19)*(16/18))

    def test_calibration_changes_probability_and_is_bounded(self):
        raw = 0.4
        calibrated = apply_platt(raw, {"scale": 1.0, "bias": 0.3})
        self.assertGreater(calibrated, raw)
        self.assertGreaterEqual(calibrated, 0.0)
        self.assertLessEqual(calibrated, 1.0)

    def test_load_model_and_apply_card_specific_parameters(self):
        model = {"schema_version": 1, "cards": {
            "dodge": {"scale": 1.0, "bias": 0.3},
            "peach": {"scale": 1.0, "bias": 0.0},
        }}
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "model.json"
            path.write_text(json.dumps(model), encoding="utf-8")
            loaded = load_calibrator(path)
        out = estimate_hand_beliefs({"dodge": 4, "peach": 2, "kill": 14}, 3, calibrator=loaded)
        self.assertGreater(out["dodge"], out["peach"])
        self.assertGreater(out["dodge"], probability_at_least_one(20, 4, 3))
        self.assertEqual(apply_platt(1.0, loaded["cards"]["dodge"]), 1.0)

    def test_v2_api_conditions_on_known_cards(self):
        result = estimate_hand_beliefs_with_knowledge(
            unseen_counts={"dodge": 3, "peach": 2, "kill": 5},
            hand_sizes={1: 3, 2: 2, 3: 1},
            known_by_seat={1: {"peach": 1}, 2: {"dodge": 1}},
            target_seats=(1, 2),
        )
        self.assertEqual(result[2]["dodge"], 1.0)
        self.assertEqual(result[1]["peach"], 1.0)
        self.assertAlmostEqual(result[1]["dodge"], 1 - (6/8)*(5/7))

    def test_reject_invalid_counts(self):
        with self.assertRaises(ValueError):
            probability_at_least_one(5, 6, 1)
        with self.assertRaises(ValueError):
            estimate_hand_beliefs({"dodge": 2, "peach": 1}, 4)
        with self.assertRaises(ValueError):
            apply_platt(1.1, {"scale": 1.0, "bias": 0.0})


if __name__ == "__main__":
    unittest.main()
