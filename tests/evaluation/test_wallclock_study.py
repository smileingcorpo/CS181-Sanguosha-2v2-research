"""Time-target design, no-search reference, timing audit and queue contracts."""
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import json
import unittest
from unittest.mock import patch

from experiments.evaluation.wallclock_study.benchmark import make_jobs, candidate, play, audit, report, group_name
from experiments.evaluation.wallclock_study.run_study import gate, audit_upstream
from experiments.evaluation.matched_runner import job_id, summarize


class WallclockStudyTests(unittest.TestCase):
    def test_design_4212_games_balanced_models_and_control_not_duplicated(self):
        jobs = make_jobs(54, 106300000, [.25, .5, 1.], ["rule", "minimax", "mappo"], Path("models"))
        self.assertEqual(len(jobs), 4212)
        self.assertEqual(len({job_id(j) for j in jobs}), len(jobs))
        self.assertEqual(len({group_name(j) for j in jobs}), 39)
        reference = [j for j in jobs if j["variant"] == "state_rule"]
        self.assertEqual(len(reference), 324)
        self.assertEqual({j["seconds"] for j in reference}, {0.})
        for key in {group_name(j) for j in jobs}:
            part = [j for j in jobs if group_name(j) == key]
            self.assertEqual(len(part), 108)
            self.assertEqual(Counter(j["candidate_team"] for j in part), {0: 54, 1: 54})
            if part[0]["opponent"] == "mappo":
                self.assertEqual(Counter(j["opponent_training_seed"] for j in part), {11: 36, 22: 36, 33: 36})
        self.assertEqual(len(make_jobs(3, 106200000, [.25], ["rule", "minimax", "mappo"], Path("models"))), 90)

    def test_reference_uses_exact_untuned_tail_policy_and_no_search(self):
        reference = candidate("state_rule", 0, 128, 77)
        guided = candidate("flat_rule", .25, 128, 77)
        self.assertEqual(type(reference), type(guided.continuation_policy))
        self.assertEqual(reference.params, guided.continuation_policy.params)
        self.assertEqual(reference.inference_mode, guided.continuation_policy.inference_mode)
        self.assertEqual(reference.inference_mode, "state_only")
        self.assertFalse(hasattr(reference, "last_stats"))

    def test_real_matches_audit_rejects_bad_timings_and_report_generates_final_plots(self):
        with TemporaryDirectory(prefix="sgs_wallclock_") as temp:
            root = Path(temp)
            (root / "games").mkdir()
            jobs = make_jobs(3, 106190000, [.0001], ["rule"], root / "models", horizon=4)
            groups = {}
            for job in jobs:
                row = play(job)
                key = job_id(job)
                row.update(job=job, job_id=key)
                (root / "games" / (key + ".json")).write_text(json.dumps(row), encoding="utf-8")
                groups.setdefault(row["group"], []).append(row)
                self.assertEqual(len(row["choice_wall_seconds"]), row["simulation_counts"]["choice_decisions"])
                if job["variant"] == "state_rule":
                    self.assertEqual(row["simulation_counts"].get("engine_steps", 0), 0)
            self.assertEqual(audit(root, jobs)["games"], 30)
            summary = {"status": "complete", "completed_games": 30, "target_games": 30,
                       "summaries": {k: summarize(rows, intervals=True) for k, rows in groups.items()}}
            args = SimpleNamespace(targets=[.0001], opponents=["rule"])
            report(root, summary, args, plot=True)
            self.assertTrue((root / "wallclock_comparison.png").exists())
            self.assertTrue((root / "wallclock_comparison.pdf").exists())
            contrasts = json.loads((root / "paired_differences.json").read_text(encoding="utf-8"))
            self.assertEqual(len(contrasts), 6)
            diagnostics = json.loads((root / "timing_diagnostics.json").read_text(encoding="utf-8"))
            self.assertEqual(len(diagnostics), 5)
            text = (root / "REPORT.md").read_text(encoding="utf-8")
            self.assertIn("Soft budgets", text)
            self.assertIn("no multiplicity correction", text)
            path = next((root / "games").glob("*.json"))
            original = path.read_text(encoding="utf-8")
            bad = json.loads(original)
            bad["choice_wall_seconds"][0] = -1.
            path.write_text(json.dumps(bad), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Invalid timing"):
                audit(root, jobs)
            path.write_text(original, encoding="utf-8")
            bad = json.loads(original)
            bad["opponent_training_seed"] = 999
            path.write_text(json.dumps(bad), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "metadata"):
                audit(root, jobs)
            path.unlink()
            with self.assertRaisesRegex(ValueError, "Missing"):
                audit(root, jobs)

    def test_gate_waits_for_complete_and_does_not_skip_failure(self):
        with TemporaryDirectory(prefix="sgs_wallgate_") as temp:
            root = Path(temp)
            self.assertFalse(gate(root)[0])
            (root / "study_status.json").write_text(json.dumps({"status": "running", "phase": "main"}))
            self.assertFalse(gate(root)[0])
            (root / "study_status.json").write_text(json.dumps({"status": "failed"}))
            with self.assertRaisesRegex(RuntimeError, "failed"):
                gate(root)
            (root / "study_status.json").write_text(json.dumps({"status": "complete", "phase": "complete"}))
            self.assertTrue(gate(root)[0])

    def test_upstream_reaudit_routes_writes_without_touching_predecessor(self):
        from experiments.evaluation.continuation_study import benchmark as prior
        with TemporaryDirectory(prefix="sgs_wall_upstream_") as temp:
            root = Path(temp)
            upstream, out = root / "previous", root / "new"
            (upstream / "pilot").mkdir(parents=True)
            out.mkdir()
            old = upstream / "pilot/audit.json"
            old.write_bytes(b"original audit unchanged")
            manifest = {"source_sha256": {}, "models_sha256": {}, "opponents": ["rule"],
                        "horizon": 8, "phases": {"pilot": {"pairs": 3, "seed": 1, "budgets": [16]}}}
            (upstream / "freeze_manifest.json").write_text(json.dumps(manifest))
            before = prior._atomic_json
            def fake(folder, jobs):
                result = {"status": "passed", "games": len(jobs)}
                prior._atomic_json(folder / "audit.json", result)
                return result
            with patch("experiments.evaluation.wallclock_study.run_study.previous_audit", side_effect=fake):
                result = audit_upstream(upstream, out)
            self.assertEqual(result["status"], "passed")
            self.assertEqual(old.read_bytes(), b"original audit unchanged")
            self.assertTrue((out / "upstream_pilot_audit.json").exists())
            self.assertIs(prior._atomic_json, before)


if __name__ == "__main__":
    unittest.main()
