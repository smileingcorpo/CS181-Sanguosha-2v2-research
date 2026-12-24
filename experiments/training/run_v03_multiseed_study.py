"""Checkpointed multi-seed v0.3 MAPPO vs paper-inspired VDMA study.

Runs matched-budget training jobs serially (one CPU thread each) so the two
algorithms do not compete for CPU. Every child writes its own resumable model
and logs. If this controller stops, rerun the same command to resume unfinished
children without repeating completed jobs.
"""
from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from experiments.training.train_mappo import atomic_json


def read_json(path: Path, default=None):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return default


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--steps", type=int, default=300_000)
    p.add_argument("--seeds", type=int, nargs="+", default=[733, 811, 907, 1009, 1103, 1201,
                                                              1301, 1409, 1511, 1601, 1709, 1801])
    p.add_argument("--eval-every", type=int, default=100_000)
    p.add_argument("--eval-pairs", type=int, default=25)
    p.add_argument("--final-pairs", type=int, default=100)
    p.add_argument("--resume", action="store_true")
    a = p.parse_args()
    if a.steps <= 0 or a.eval_every <= 0 or a.eval_pairs <= 0 or a.final_pairs <= 0:
        p.error("step and evaluation counts must be positive")
    if len(set(a.seeds)) != len(a.seeds):
        p.error("seeds must be unique")
    root = a.out.resolve()
    root.mkdir(parents=True, exist_ok=True)
    lock = root / "study.lock"
    try:
        with lock.open("x", encoding="utf-8") as f:
            f.write(str(os.getpid()))
    except FileExistsError:
        raise SystemExit(f"Study lock exists: {lock}; verify no prior controller is running before removing it.")

    runs = [(method, seed) for seed in a.seeds for method in ("mappo", "vdma")]
    start = time.perf_counter()
    try:
        config = {"ruleset": "v0.3", "steps": a.steps, "seeds": a.seeds,
                  "methods": ["mappo_centralized_critic", "paper_vdma_core"],
                  "training_opponent": "fixed", "paired_training_seeds": True,
                  "eval_every": a.eval_every, "eval_pairs": a.eval_pairs,
                  "final_pairs_per_seed": a.final_pairs, "workers": 1}
        manifest = root / "manifest.json"
        if manifest.exists() and read_json(manifest) != config:
            raise SystemExit("Existing study manifest differs; use the exact same settings to resume.")
        if not manifest.exists():
            atomic_json(manifest, config)

        for index, (method, seed) in enumerate(runs, 1):
            name = f"{method}_seed{seed}"
            out = root / name
            status_path = out / "status.json"
            status = read_json(status_path, {}) or {}
            if status.get("status") == "complete" and status.get("steps", 0) >= a.steps:
                print(f"[{index}/{len(runs)}] already complete: {name}", flush=True)
                continue
            if status_path.exists() and not a.resume:
                raise SystemExit(f"Incomplete run exists ({name}); rerun controller with --resume")
            out.mkdir(parents=True, exist_ok=True)
            if method == "mappo":
                cmd = [sys.executable, "-B", "-u", "-m", "experiments.training.train_mappo",
                       "--out", str(out), "--steps", str(a.steps), "--ruleset", "v0.3",
                       "--seed", str(seed), "--critic-mode", "centralized", "--opponent", "fixed",
                       "--threads", "1", "--eval-every", str(a.eval_every),
                       "--eval-pairs", str(a.eval_pairs), "--final-pairs", str(a.final_pairs),
                       "--validation-seed", "91000000", "--test-seed", "96000000",
                       "--validation-opponents", "fixed", "--final-opponents", "fixed",
                       "--save-best-validation", "--archive-full", "--save-evaluation-rows"]
            else:
                cmd = [sys.executable, "-B", "-u", "-m", "experiments.training.paper_vdma.train",
                       "--out", str(out), "--steps", str(a.steps), "--ruleset", "v0.3",
                       "--seed", str(seed), "--mode", "vdma_core", "--opponent", "fixed",
                       "--eval-every", str(a.eval_every), "--eval-pairs", str(a.eval_pairs),
                       "--validation-seed", "91000000", "--validation-opponents", "fixed",
                       "--save-best-validation", "--archive-full"]
            if (out / "latest.pt").exists():
                cmd.append("--resume")
            log_path = root / f"{name}.log"
            atomic_json(root / "controller_status.json", {
                "status": "running", "pid": os.getpid(), "current_run": name,
                "run_index": index, "run_count": len(runs), "started_unix": time.time(),
                "elapsed_seconds": time.perf_counter() - start, "config": config})
            print(f"[{index}/{len(runs)}] start {name}", flush=True)
            with log_path.open("a", encoding="utf-8") as log:
                child = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT,
                                         creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0)
                rc = child.wait()
            status = read_json(status_path, {}) or {}
            print(f"[{index}/{len(runs)}] {name}: rc={rc}, status={status.get('status')}, steps={status.get('steps')}", flush=True)
            if rc != 0:
                atomic_json(root / "controller_status.json", {
                    "status": "failed", "failed_run": name, "return_code": rc,
                    "run_index": index, "run_count": len(runs),
                    "elapsed_seconds": time.perf_counter() - start})
                raise SystemExit(rc)

        states = {}
        for method, seed in runs:
            name = f"{method}_seed{seed}"
            states[name] = read_json(root / name / "status.json", {"status": "missing"})
        all_done = all(x.get("status") == "complete" and x.get("steps", 0) >= a.steps
                       for x in states.values())
        atomic_json(root / "controller_status.json", {
            "status": "complete" if all_done else "incomplete", "run_count": len(runs),
            "completed_runs": sum(x.get("status") == "complete" and x.get("steps", 0) >= a.steps
                                   for x in states.values()),
            "runs": states, "elapsed_seconds": time.perf_counter() - start})
        print(f"Study controller finished: {sum(x.get('status') == 'complete' for x in states.values())}/{len(runs)} complete", flush=True)
    finally:
        try:
            lock.unlink()
        except FileNotFoundError:
            pass


if __name__ == "__main__":
    main()
