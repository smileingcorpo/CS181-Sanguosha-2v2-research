"""Wait for the predecessor audit, then run frozen soft-time experiments."""
from __future__ import annotations
import argparse
from collections import defaultdict
from datetime import datetime, timedelta, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from experiments.evaluation.wallclock_study.benchmark import make_jobs, audit, _atomic_json
from experiments.evaluation.continuation_study.benchmark import make_jobs as previous_jobs, audit as previous_audit


def now():
    return datetime.now(timezone(timedelta(hours=8))).isoformat()


def verify(root):
    manifest = json.loads((root / "freeze_manifest.json").read_text(encoding="utf-8"))
    for folder, key in [(root / "source_snapshot", "source_sha256"), (root / "models", "models_sha256")]:
        for name, digest in manifest[key].items():
            if hashlib.sha256((folder / name).read_bytes()).hexdigest() != digest:
                raise ValueError("Frozen dependency changed: " + name)
    if not Path(__file__).resolve().is_relative_to(root / "source_snapshot"):
        raise RuntimeError("Controller must run from its frozen source snapshot")
    return manifest


def gate(upstream):
    path = upstream / "study_status.json"
    if not path.exists():
        return False, "Predecessor status missing"
    try:
        state = json.loads(path.read_text(encoding="utf-8-sig"))
    except (json.JSONDecodeError, PermissionError):
        return False, "Predecessor status temporarily unreadable"
    if state.get("status") == "failed":
        raise RuntimeError("Predecessor failed; refusing to bypass its audit")
    ready = state.get("status") == "complete" and state.get("phase") == "complete"
    return ready, "Predecessor complete; full audit required" if ready else "Waiting for predecessor completion"


def audit_upstream(upstream, destination):
    manifest = json.loads((upstream / "freeze_manifest.json").read_text(encoding="utf-8"))
    for folder, key in [(upstream / "source_snapshot", "source_sha256"), (upstream / "models", "models_sha256")]:
        for name, digest in manifest[key].items():
            if hashlib.sha256((folder / name).read_bytes()).hexdigest() != digest:
                raise ValueError("Predecessor frozen dependency changed: " + name)
    # Reuse the exact old verifier, but route its audit writes to this study.
    # No predecessor record, configuration or audit file is rewritten.
    from experiments.evaluation.continuation_study import benchmark as prior
    original_writer = prior._atomic_json
    results = {}
    try:
        prior._atomic_json = lambda path, data: _atomic_json(
            destination / ("upstream_" + Path(path).parent.name + "_audit.json"), data)
        for phase, config in manifest["phases"].items():
            jobs = previous_jobs(config["pairs"], config["seed"], config["budgets"],
                                 manifest["opponents"], upstream / "models", manifest["horizon"])
            results[phase] = previous_audit(upstream / phase, jobs)
    finally:
        prior._atomic_json = original_writer
    return {"verified_china": now(), "status": "passed", "phases": results,
            "source_and_model_hashes_verified": True}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    if args.workers <= 0:
        parser.error("Positive workers required")
    root = args.root.resolve()
    manifest = verify(root)
    upstream = Path(manifest["upstream"])
    lock = root / "study.lock"
    with lock.open("x", encoding="utf-8") as handle:
        handle.write(str(os.getpid()))
    state = {"status": "waiting", "phase": "upstream", "pid": os.getpid(), "workers": args.workers,
             "started_china": now(), "upstream": str(upstream),
             "pilot_target_games": 90, "main_target_games": 4212}
    child = None
    def save(**extra):
        state.update(extra)
        state["updated_china"] = now()
        _atomic_json(root / "study_status.json", state)
        lines = ["# Soft wall-clock Monte Carlo study", "", f'Status: {state["status"]}; phase: {state["phase"]}',
            f'Pilot: {state.get("pilot_completed_games", 0)}/{state["pilot_target_games"]}',
            f'Main: {state.get("main_completed_games", 0)}/{state["main_target_games"]}', "",
            "Targets 0.25, 0.5, 1 second; four search variants plus exact no-search rule scorer.",
            "Soft complete-simulation stopping: actual wall/CPU timings and overruns are reported.",
            "No tuning on pilot wins. No remote workers or artificial delays."]
        (root / "STATUS.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    try:
        while True:
            ready, reason = gate(upstream)
            save(reason=reason)
            if ready:
                break
            time.sleep(30)
        _atomic_json(root / "upstream_audit.json", audit_upstream(upstream, root))
        for phase in ("pilot", "main"):
            config = manifest["phases"][phase]
            jobs = make_jobs(config["pairs"], config["seed"], config["targets"],
                             manifest["opponents"], root / "models", manifest["horizon"])
            summary_path = root / phase / "summary.json"
            previous = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else {}
            save(status="running", phase=phase, **{phase + "_target_games": len(jobs),
                phase + "_completed_games": previous.get("completed_games", 0)})
            if previous.get("status") != "complete":
                command = [sys.executable, "-B", "-u", "-m", "experiments.evaluation.wallclock_study.benchmark",
                    "--out", str(root / phase), "--models", str(root / "models"),
                    "--pairs", str(config["pairs"]), "--seed", str(config["seed"]),
                    "--targets", *map(str, config["targets"]), "--opponents", *manifest["opponents"],
                    "--horizon", str(manifest["horizon"]), "--workers", str(args.workers), "--resume"]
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
                                pass
                        time.sleep(10)
                    if child.returncode:
                        raise RuntimeError(f"{phase} process failed; inspect {phase}_stdout.log")
                child = None
            result = audit(root / phase, jobs)
            verify(root)
            save(child_pid=None, **{phase + "_completed_games": result["games"]})
            if phase == "pilot":
                rows = [json.loads(p.read_text(encoding="utf-8")) for p in (root / phase / "games").glob("*.json")]
                grouped = defaultdict(list)
                for row in rows:
                    grouped[row["job"]["variant"], row["job"]["opponent"]].append(row)
                projected = 0.
                main = manifest["phases"]["main"]
                for (variant, opponent), part in grouped.items():
                    mean = sum(r["elapsed_seconds"] for r in part) / len(part)
                    if variant == "state_rule":
                        projected += mean * main["pairs"] * 2
                    else:
                        for target in main["targets"]:
                            projected += mean * target / config["targets"][0] * main["pairs"] * 2
                timing = {"created_china": now(), "estimated_main_hours": projected / args.workers / 3600,
                          "caution": "Pilot linear projection, not a deadline or tuning rule",
                          "configuration_changed_after_pilot": False}
                _atomic_json(root / "timing_projection.json", timing)
                save(timing_projection=timing)
        verify(root)
        save(status="complete", phase="complete", child_pid=None, finished_china=now())
    except BaseException as exc:
        save(status="failed", error=repr(exc), child_pid=child.pid if child and child.poll() is None else None)
        raise
    finally:
        lock.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
