"""Run a correctness/timing pilot, then a predeclared continuation ablation.

Must run from its frozen source snapshot. Resume only after checking stale locks
and that no old runner remains alive. No restart service or remote work is used.
"""
from __future__ import annotations
import argparse
from datetime import datetime, timedelta, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from experiments.evaluation.continuation_study.benchmark import make_jobs, audit, _atomic_json


def now():
    return datetime.now(timezone(timedelta(hours=8))).isoformat()


def verify(root):
    manifest = json.loads((root / "freeze_manifest.json").read_text(encoding="utf-8"))
    snapshot = root / "source_snapshot"
    for folder, key in [(snapshot, "source_sha256"), (root / "models", "models_sha256")]:
        for name, digest in manifest[key].items():
            if hashlib.sha256((folder / name).read_bytes()).hexdigest() != digest:
                raise ValueError("Frozen dependency changed: " + name)
    if not Path(__file__).resolve().is_relative_to(snapshot):
        raise RuntimeError("Run this controller from its frozen source snapshot")
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    if args.workers <= 0:
        parser.error("Positive worker count required")
    root = args.root.resolve()
    manifest = verify(root)
    lock = root / "study.lock"
    with lock.open("x", encoding="utf-8") as handle:
        handle.write(str(os.getpid()))
    state = {"status": "running", "phase": "starting", "pid": os.getpid(),
             "started_china": now(), "workers": args.workers,
             "selection": "Frozen before pilot; pilot is for correctness/timing only"}
    child = None
    def save(**extra):
        state.update(extra)
        state["updated_china"] = now()
        _atomic_json(root / "study_status.json", state)
        lines = ["# Monte Carlo continuation optimization", "",
                 f'Status: {state["status"]}; phase: {state["phase"]}',
                 f'Pilot: {state.get("pilot_completed_games", 0)}/{state.get("pilot_target_games", 72)}',
                 f'Main: {state.get("main_completed_games", 0)}/{state.get("main_target_games", 2592)}', "",
                 "Change: uniform random tail -> existing fixed-rule state-only tail.",
                 "Same work budgets and frozen opponents; wall time reported separately.",
                 "No claim of improvement until final matched evaluations."]
        (root / "STATUS.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    try:
        for phase in ("pilot", "main"):
            config = manifest["phases"][phase]
            jobs = make_jobs(config["pairs"], config["seed"], config["budgets"],
                             manifest["opponents"], root / "models", manifest["horizon"])
            summary_path = root / phase / "summary.json"
            previous = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else {}
            save(phase=phase, **{phase + "_target_games": len(jobs),
                               phase + "_completed_games": previous.get("completed_games", 0)})
            if previous.get("status") != "complete":
                command = [sys.executable, "-B", "-u", "-m",
                    "experiments.evaluation.continuation_study.benchmark",
                    "--out", str(root / phase), "--models", str(root / "models"),
                    "--pairs", str(config["pairs"]), "--seed", str(config["seed"]),
                    "--budgets", *map(str, config["budgets"]), "--horizon", str(manifest["horizon"]),
                    "--opponents", *manifest["opponents"], "--workers", str(args.workers), "--resume"]
                with (root / (phase + "_stdout.log")).open("a", encoding="utf-8") as handle:
                    child = subprocess.Popen(command, cwd=root / "source_snapshot", stdout=handle,
                        stderr=subprocess.STDOUT,
                        creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0)
                    save(child_pid=child.pid)
                    while child.poll() is None:
                        if summary_path.exists():
                            try:
                                summary = json.loads(summary_path.read_text(encoding="utf-8"))
                                save(**{phase + "_completed_games": summary["completed_games"]})
                            except (json.JSONDecodeError, PermissionError):
                                pass  # A status read never changes experimental settings.
                        time.sleep(10)
                    if child.returncode:
                        raise RuntimeError(f"{phase} failed; inspect {phase}_stdout.log")
                child = None
            result = audit(root / phase, jobs)
            verify(root)
            save(child_pid=None, **{phase + "_completed_games": result["games"]})
            if phase == "pilot":
                # Project each method/policy/opponent independently. Main budgets
                # are fixed; this estimate is not a performance-based selection.
                rows = [json.loads(path.read_text(encoding="utf-8"))
                        for path in (root / phase / "games").glob("*.json")]
                estimated_total = 0.
                pilot_budget = config["budgets"][0]
                for method in ("flat", "ismcts"):
                    for policy in ("random", "rule"):
                        for opponent in manifest["opponents"]:
                            part = [r for r in rows if r["job"]["method"] == method
                                    and r["job"]["continuation"] == policy
                                    and r["job"]["opponent"] == opponent]
                            seconds = sum(r["elapsed_seconds"] for r in part) / len(part)
                            for budget in manifest["phases"]["main"]["budgets"]:
                                estimated_total += seconds * budget / pilot_budget * manifest["phases"]["main"]["pairs"] * 2
                projection = {"created_china": now(), "main_estimated_hours": estimated_total / args.workers / 3600,
                              "caution": "Rough linear timing projection, not a time guarantee or stopping rule",
                              "pilot_not_used_for_tuning": True}
                _atomic_json(root / "timing_projection.json", projection)
                save(timing_projection=projection)
        verify(root)
        save(status="complete", phase="complete", child_pid=None, finished_china=now())
    except BaseException as exc:
        save(status="failed", error=repr(exc), child_pid=child.pid if child and child.poll() is None else None)
        raise
    finally:
        lock.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
