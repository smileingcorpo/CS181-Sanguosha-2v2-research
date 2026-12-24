"""Paired-design, audit, adapter and report contracts for continuation ablation."""
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import json
import unittest

from experiments.evaluation.continuation_study.benchmark import make_jobs, group_name, candidate, play, audit, report
from experiments.evaluation.matched_runner import job_id
from sgs2v2.agents.rollout.budgeted import BudgetedFlatRolloutAgent
from sgs2v2.agents.mcts.agent import InformationSetMCTSAgent


class ContinuationStudyTests(unittest.TestCase):
    def test_formal_design_balances_seeds_teams_and_models(self):
        jobs = make_jobs(54, 106100000, [1024, 4096], ["rule", "minimax", "mappo"], Path("models"))
        self.assertEqual(len(jobs), 2592)
        self.assertEqual(len({job_id(j) for j in jobs}), len(jobs))
        groups = {group_name(j) for j in jobs}
        self.assertEqual(len(groups), 24)
        for key in groups:
            part = [j for j in jobs if group_name(j) == key]
            self.assertEqual(len(part), 108)
            self.assertEqual(Counter(j["candidate_team"] for j in part), {0: 54, 1: 54})
            if part[0]["opponent"] == "mappo":
                self.assertEqual(Counter(j["opponent_training_seed"] for j in part), {11: 36, 22: 36, 33: 36})
        reference = {(j["method"], j["budget"], j["opponent"], j["seed"], j["candidate_team"]): j
                     for j in jobs if j["continuation"] == "random"}
        for j in jobs:
            key = j["method"], j["budget"], j["opponent"], j["seed"], j["candidate_team"]
            self.assertEqual(j["opponent_training_seed"], reference[key]["opponent_training_seed"])

    def test_random_reference_is_exact_legacy_class_not_reimplementation(self):
        self.assertIs(type(candidate("flat", "random", budget=32)), BudgetedFlatRolloutAgent)
        self.assertIs(type(candidate("ismcts", "random", budget=32)), InformationSetMCTSAgent)

    def test_real_games_and_strict_audit_then_no_missing_or_tampered_results(self):
        with TemporaryDirectory(prefix="sgs_continuation_") as temp:
            root = Path(temp)
            (root / "games").mkdir()
            jobs = make_jobs(3, 106000000, [16], ["rule"], root / "models", horizon=4)
            # Four variants, complete team swaps. Full production model balance
            # is covered separately, avoiding loading neural nets in this test.
            for job in jobs:
                row = play(job)
                key = job_id(job)
                row.update(job=job, job_id=key)
                self.assertEqual(len(row["first_decisions"]), 4)
                self.assertIn("root_scores", row["first_decisions"][0])
                (root / "games" / (key + ".json")).write_text(json.dumps(row), encoding="utf-8")
            result = audit(root, jobs)
            self.assertEqual(result["games"], 24)
            path = next((root / "games").glob("*.json"))
            original = path.read_text(encoding="utf-8")
            bad = json.loads(original)
            bad["simulation_counts"]["engine_steps"] += 1
            path.write_text(json.dumps(bad), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "budget mismatch"):
                audit(root, jobs)
            path.write_text(original, encoding="utf-8")
            bad = json.loads(original)
            bad["opponent_training_seed"] = 999
            path.write_text(json.dumps(bad), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "metadata mismatch"):
                audit(root, jobs)
            path.write_text(original, encoding="utf-8")
            guided_path = next(p for p in (root / "games").glob("*.json")
                               if json.loads(p.read_text(encoding="utf-8"))["job"]["continuation"] == "rule")
            guided_original = guided_path.read_text(encoding="utf-8")
            bad = json.loads(guided_original)
            bad["continuation_counts"]["steps"] += 1
            guided_path.write_text(json.dumps(bad), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "continuation accounting"):
                audit(root, jobs)
            guided_path.write_text(guided_original, encoding="utf-8")
            path.unlink()
            with self.assertRaisesRegex(ValueError, "Missing"):
                audit(root, jobs)

    def test_report_is_readable_and_labels_interim_selection_bias(self):
        with TemporaryDirectory(prefix="sgs_cont_report_") as temp:
            out = Path(temp)
            args = SimpleNamespace(opponents=["rule"], budgets=[32])
            summary = {"status": "running", "completed_games": 0, "target_games": 24, "summaries": {}}
            report(out, summary, args)
            text = (out / "REPORT.md").read_text(encoding="utf-8")
            self.assertIn("\n", text)
            self.assertIn("unfinished slow games", text)
            self.assertIn("do not imply equal wall time", text)


if __name__ == "__main__":
    unittest.main()
