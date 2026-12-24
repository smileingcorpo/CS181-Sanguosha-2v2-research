"""Checks for evidence-sensitive scoring and saved-experiment audit integrity."""
from copy import deepcopy
import json
import unittest

from experiments.evaluation.ablate_scoring_inference import MATCHUPS, validate_resume
from experiments.evaluation.audit_scoring_comparison import validate_report
from sgs2v2.engine import Game
from sgs2v2.agents.probability.agent import AgentParams, HeuristicAgent, observe_beliefs


class ScoringComparisonAuditTests(unittest.TestCase):
    def report(self):
        return {"status": "complete", "config": {"seed_start": 1, "games_per_side": 1},
                "games": [{"a": a, "b": b, "seed": 1, "a_team": team,
                           "result": "win", "score": 1.0}
                          for a, b in MATCHUPS for team in (0, 1)]}

    def test_accept_complete_unique_seed_side_blocks(self):
        self.assertEqual(validate_report(self.report())["unique_games"], 18)

    def test_reject_duplicate_side_with_unchanged_record_count(self):
        report = self.report()
        report["games"][1] = deepcopy(report["games"][0])
        with self.assertRaises(ValueError):
            validate_report(report)

    def test_reject_mismatched_outcome_and_score(self):
        report = self.report()
        report["games"][0]["score"] = .5
        with self.assertRaises(ValueError):
            validate_report(report)

    def test_resume_accepts_json_list_representation_of_tuple_matchups(self):
        config = {"matchups": MATCHUPS, "seed": 1}
        hashes = {"engine.py": "same-version"}
        saved = {"config": json.loads(json.dumps(config)), "source_sha256": hashes}
        validate_resume(saved, config, hashes)
        with self.assertRaisesRegex(ValueError, "config mismatch"):
            validate_resume(saved, {"matchups": MATCHUPS, "seed": 2}, hashes)
        with self.assertRaisesRegex(ValueError, "source hashes changed"):
            validate_resume(saved, config, {"engine.py": "different-version"})

    def test_exact_history_can_activate_bonus_while_other_modes_cannot(self):
        obs = Game(9283).observe(0)
        obs["players"][1]["hand_count"] = 1
        obs["log"].append({"kind": "stolen_hand", "source": 1,
                           "target": 0, "card": "draw2"})
        action = {"type": "use_dismantle", "target": 1, "choice": "random_hand"}
        for mode in ("deck_prior", "state_only", "history_plus_state"):
            standard = HeuristicAgent(AgentParams(threat_target_bonus=0), inference_mode=mode)
            emphasis = HeuristicAgent(AgentParams(threat_target_bonus=3), inference_mode=mode)
            beliefs = observe_beliefs(obs, mode=mode)
            threat = emphasis.target_hand_threat_bonus(1, beliefs, obs)
            if mode == "history_plus_state":
                self.assertGreater(threat, 0)
            else:
                self.assertEqual(threat, 0)
            delta = emphasis.score_action(obs, action, beliefs) - standard.score_action(obs, action, beliefs)
            self.assertAlmostEqual(delta, 3 * threat)


if __name__ == "__main__":
    unittest.main()
