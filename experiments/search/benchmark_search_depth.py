"""Checkpointed long-run experiments separating search depth and leaf evaluation.

No waits pad the run duration: new complete seed blocks are scheduled while the
minimum active wall-time target is unmet. The maximum time stops new submissions;
already-running full-depth games finish normally. Depth is never reduced silently.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import statistics
import time
import traceback

from experiments.evaluation.benchmark_belief_rollout import summarize
from sgs2v2.agents.search.agent import BeliefSearchAgent, DEFAULT_EVALUATORS, EVALUATORS, LEAF_CONFIG
from sgs2v2.engine import Game
from sgs2v2.agents.probability.agent import AgentParams, HeuristicAgent

SOURCE_PATHS = ("sgs2v2/engine.py", "sgs2v2/agents/search/agent.py",
                "sgs2v2/inference/belief_sampling.py", "sgs2v2/inference/private_card_knowledge.py",
                "sgs2v2/agents/probability/agent.py", "sgs2v2/inference/probability_inference.py",
                "experiments/evaluation/benchmark_belief_rollout.py", "experiments/search/benchmark_search_depth.py")


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def atomic_json(path: Path, payload):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def make_profiles(depths: list[int], eval_depth: int, evaluators: list[str],
                  full_factorial: bool = False) -> list[dict]:
    profiles = [{"id": "heuristic_control", "depth": 0, "evaluator": None}]
    combinations = ([(d, e) for d in depths for e in evaluators] if full_factorial else
                    [(d, "material") for d in depths] + [(eval_depth, e) for e in evaluators])
    for depth, evaluator in combinations:
        profile = {"id": f"d{depth}_{evaluator}", "depth": depth, "evaluator": evaluator}
        if profile not in profiles:
            profiles.append(profile)
    return profiles


def job_key(profile: dict, seed: int, team: int) -> str:
    return f"{profile['id']}_seed{seed}_team{team}"


def play_job(profile: dict, seed: int, team: int, samples: int, run_dir: str) -> dict:
    directory = Path(run_dir)
    key = job_key(profile, seed, team)
    progress = directory / "progress" / f"{key}.json"
    started = time.perf_counter()
    import os
    state = {"job": key, "profile": profile["id"], "seed": seed,
             "candidate_team": team, "pid": os.getpid(), "started_utc": utc_now()}
    game = Game(seed)
    candidate = {seat: (BeliefSearchAgent(depth=profile["depth"], samples=samples,
                                         seed=seed * 1009 + seat * 7919,
                                         evaluator=profile["evaluator"])
                        if profile["depth"] else HeuristicAgent())
                 for seat in range(4) if game.players[seat]["team"] == team}
    opponent = HeuristicAgent(AgentParams())
    decisions, candidate_decisions = 0, 0
    candidate_seconds, candidate_cpu = 0., 0.
    node_counts, action_counts = Counter(), Counter()
    decision_times = []
    max_depth = 0
    next_progress = 0.
    try:
        while not game.terminal:
            now = time.perf_counter()
            if now >= next_progress:
                atomic_json(progress, {**state, "status": "running", "updated_utc": utc_now(),
                    "decisions": decisions, "turns": game.turn_count, "current_seat": game.current,
                    "candidate_decisions": candidate_decisions, "candidate_seconds": candidate_seconds,
                    "nodes": node_counts["nodes"], "elapsed_seconds": now - started})
                next_progress = now + 15.
            seat = game.current
            obs = game.observe(seat)
            if seat in candidate:
                tick, cpu_tick = time.perf_counter(), time.process_time()
                agent = candidate[seat]
                action = agent.choose_action(obs)
                duration = time.perf_counter() - tick
                candidate_cpu += time.process_time() - cpu_tick
                candidate_seconds += duration
                decision_times.append(duration)
                candidate_decisions += 1
                action_counts[action["type"]] += 1
                if isinstance(agent, BeliefSearchAgent):
                    stats = asdict(agent.last_stats)
                    for name in ("nodes", "edges", "leaves", "terminals", "cutoffs", "worlds"):
                        node_counts[name] += stats[name]
                    max_depth = max(max_depth, stats["max_depth_reached"])
            else:
                action = opponent.choose_action(obs)
            if action not in obs["legal_actions"]:
                raise AssertionError("Agent returned an illegal action")
            game.step(action)
            decisions += 1
            if decisions > 10000:
                raise RuntimeError("Game decision limit exceeded")
        result = "draw" if game.winner is None else "win" if game.winner == team else "loss"
        row = {"key": key, "profile": profile["id"], "depth": profile["depth"],
               "evaluator": profile["evaluator"], "seed": seed, "candidate_team": team,
               "opponent": "frozen_default_heuristic", "result": result,
               "score": {"win": 1., "draw": .5, "loss": 0.}[result],
               "winner": game.winner, "turns": game.turn_count, "decisions": decisions,
               "candidate_decisions": candidate_decisions, "candidate_seconds": candidate_seconds,
               "candidate_cpu_seconds": candidate_cpu, "search_counts": dict(node_counts),
               "max_depth_reached": max_depth, "candidate_actions": dict(action_counts),
               "candidate_decision_seconds": decision_times,
               "elapsed_seconds": time.perf_counter() - started,
               "finished_utc": utc_now()}
        atomic_json(directory / "games" / f"{key}.json", row)
        atomic_json(progress, {**state, "status": "complete", "updated_utc": utc_now(),
                              "result": result, "decisions": decisions})
        return row
    except BaseException:
        atomic_json(progress, {**state, "status": "failed", "updated_utc": utc_now(),
                              "traceback": traceback.format_exc()})
        raise


def profile_summary(rows: list[dict], seed: int) -> dict:
    result = summarize(rows, seed)
    times = sorted(t for r in rows for t in r["candidate_decision_seconds"])
    result["mean_candidate_cpu_seconds"] = sum(r["candidate_cpu_seconds"] for r in rows) / len(rows)
    result["decision_p50_seconds"] = statistics.median(times) if times else 0.
    result["decision_p95_seconds"] = times[min(len(times)-1, int(len(times)*.95))] if times else 0.
    result["decision_max_seconds"] = max(times, default=0.)
    counts = Counter()
    for row in rows:
        counts.update(row["search_counts"])
    result["search_counts"] = dict(counts)
    result["mean_nodes_per_candidate_decision"] = counts["nodes"] / max(1, result["candidate_decisions"])
    result["max_depth_reached"] = max(r["max_depth_reached"] for r in rows)
    return result


def paired_contrast(rows: list[dict], candidate: str, reference: str, seed: int) -> dict:
    """Matched difference against the SAME fixed opponent, grouped by seed."""
    import random
    by_profile = {name: {(r["seed"], r["candidate_team"]): r for r in rows if r["profile"] == name}
                  for name in (candidate, reference)}
    common = by_profile[candidate].keys() & by_profile[reference].keys()
    seeds = sorted({s for s, team in common if (s, 0) in common and (s, 1) in common})
    differences = [sum(by_profile[candidate][(s,t)]["score"] - by_profile[reference][(s,t)]["score"]
                       for t in (0,1)) / 2 for s in seeds]
    interval = None
    if len(seeds) >= 2:
        rng = random.Random(seed)
        draws = sorted(sum(rng.choices(differences, k=len(differences))) / len(differences)
                       for _ in range(3000))
        interval = [draws[75], draws[2924]]
    return {"candidate": candidate, "reference": reference, "paired_seeds": len(seeds),
            "matched_games": 2 * len(seeds),
            "score_rate_difference": statistics.mean(differences) if differences else None,
            "paired_seed_95_ci": interval,
            "degenerate_observed_block_distribution": bool(differences) and len(set(differences)) == 1}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--depths", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    parser.add_argument("--eval-depth", type=int, default=3)
    parser.add_argument("--evaluators", choices=EVALUATORS, nargs="+", default=list(DEFAULT_EVALUATORS))
    parser.add_argument("--full-factorial", action="store_true",
                        help="test every evaluator at every requested depth")
    parser.add_argument("--samples", type=int, default=8)
    parser.add_argument("--games-per-side", type=int, default=50)
    parser.add_argument("--seed", type=int, default=950000)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--min-hours", type=float, default=4.)
    parser.add_argument("--max-hours", type=float, default=12.)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if min(args.depths + [args.eval_depth, args.samples, args.games_per_side, args.workers]) < 1:
        parser.error("depths, samples, games-per-side, and workers must be positive")
    if not 0 <= args.min_hours <= args.max_hours or args.max_hours <= 0:
        parser.error("require 0 <= min-hours <= max-hours and max-hours > 0")
    directory = args.run_dir.resolve()
    directory.mkdir(parents=True, exist_ok=True)
    for name in ("games", "progress"):
        (directory / name).mkdir(exist_ok=True)
    # Exclusive lifetime lock: a second writer cannot race checkpoint files.
    lock = directory / "runner.lock"
    try:
        descriptor = lock.open("x", encoding="ascii")
    except FileExistsError:
        parser.error("runner.lock exists; verify the old process has exited before removing the stale lock")
    import os
    descriptor.write(str(os.getpid()))
    descriptor.close()
    try:
        run(args, directory)
    finally:
        lock.unlink(missing_ok=True)


def run(args, directory):
    profiles = make_profiles(args.depths, args.eval_depth, args.evaluators, args.full_factorial)
    root = Path(__file__).resolve().parents[2]
    provenance = {p: hashlib.sha256((root / p).read_bytes()).hexdigest() for p in SOURCE_PATHS}
    config = {"profiles": profiles, "full_factorial": args.full_factorial,
              "depth_sweep": [f"d{d}_material" for d in args.depths],
              "evaluator_sweep": [f"d{args.eval_depth}_{e}" for e in args.evaluators],
              "samples": args.samples, "games_per_side_per_block": args.games_per_side,
              "seed": args.seed, "workers": args.workers, "min_hours": args.min_hours,
              "max_hours": args.max_hours, "leaf_config": LEAF_CONFIG,
              "opponent": "frozen_default_heuristic", "opponent_parameters": asdict(AgentParams()),
              "depth_unit": "actual decision edges including root, responses, discards; not turns",
              "search": "full-width sampled-world team minimax, alpha-beta, no beam or node cap",
              "information": "only own observation at root; perfect-information approximation inside samples",
              "time_budget": "stop submitting at max-hours; finish in-flight games; no padding sleeps",
              "reward": {"win": 1., "draw": .5, "loss": 0.},
              "single_root_action": "return immediately, no search needed"}
    path = directory / "report.json"
    previous = None
    if path.exists():
        if not args.resume:
            raise ValueError("report exists; use --resume")
        previous = json.loads(path.read_text(encoding="utf-8"))
        if previous["config"] != config or previous["source_sha256"] != provenance:
            raise ValueError("Resume configuration/source mismatch")
    elif args.resume:
        raise ValueError("No report to resume")
    report = {"status": "running", "started_utc": previous["started_utc"] if previous else utc_now(),
              "config": config, "source_sha256": provenance,
              "execution_segments": previous["execution_segments"] if previous else [],
              "completed_blocks": 0, "scheduled_blocks": previous.get("scheduled_blocks", 1) if previous else 1}
    segment = {"started_utc": utc_now(), "pid": os.getpid(), "active_elapsed_seconds": 0.}
    past_seconds = sum(s["active_elapsed_seconds"] for s in report["execution_segments"])
    report["execution_segments"].append(segment)
    started = time.perf_counter()
    rows = [json.loads(p.read_text(encoding="utf-8")) for p in (directory / "games").glob("*.json")]
    keys = [r["key"] for r in rows]
    if len(keys) != len(set(keys)):
        raise ValueError("Duplicate saved game keys")
    done = set(keys)
    summaries = {}
    next_summary = 0.

    def elapsed():
        return past_seconds + time.perf_counter() - started

    def jobs_for(block):
        for offset in range(args.games_per_side):
            seed = args.seed + block * args.games_per_side + offset
            for team in (0, 1):
                for profile in profiles:
                    yield profile, seed, team

    def save(active, force=False):
        nonlocal summaries, next_summary
        now = time.perf_counter()
        if force or now >= next_summary:
            summaries = {p["id"]: profile_summary(part, args.seed)
                         for p in profiles if (part := [r for r in rows if r["profile"] == p["id"]])}
            next_summary = now + 60.
        segment["active_elapsed_seconds"] = now - started
        report.update({"updated_utc": utc_now(), "active_elapsed_seconds": elapsed(),
                       "completed_games": len(rows), "summaries": summaries, "active_jobs": active})
        atomic_json(path, report)
        lines = ["# Search experiment status", "", f"Status: {report['status']}",
                 f"Updated (UTC): {report['updated_utc']}",
                 f"Elapsed active wall hours: {elapsed()/3600:.3f}",
                 f"Completed games: {len(rows)}", f"Active jobs: {len(active)}", "",
                 "Profile | Completed games | Win rate | Mean decision seconds", "---|---:|---:|---:"]
        for name, s in summaries.items():
            lines.append(f"{name} | {s['games']} | {s['win_rate']:.3f} | {s['seconds_per_candidate_decision']:.4f}")
        lines.extend(["", "Partial results are provisional. Per-game progress is in progress/.",
                      "depth sweep: " + ", ".join(config["depth_sweep"]),
                      "evaluator sweep: " + ", ".join(config["evaluator_sweep"])])
        (directory / "STATUS.md").write_text("\n".join(lines)+"\n", encoding="utf-8")

    pending = {}
    save([], True)
    try:
        with ProcessPoolExecutor(max_workers=args.workers) as executor:
            for block in range(report["scheduled_blocks"]):
                if all(job_key(p,s,t) in done for p,s,t in jobs_for(block)):
                    report["completed_blocks"] += 1
            block = report["completed_blocks"]
            while True:
                report["scheduled_blocks"] = max(report["scheduled_blocks"], block + 1)
                job_iter = iter((p,s,t) for p,s,t in jobs_for(block) if job_key(p,s,t) not in done)
                exhausted = False
                while pending or not exhausted:
                    while len(pending) < args.workers and not exhausted:
                        if elapsed() >= args.max_hours * 3600:
                            exhausted = True
                            report["status"] = "budget_exhausted"
                            break
                        try:
                            profile, seed, team = next(job_iter)
                        except StopIteration:
                            exhausted = True
                            break
                        future = executor.submit(play_job, profile, seed, team, args.samples, str(directory))
                        pending[future] = job_key(profile, seed, team)
                    if pending:
                        completed, _ = wait(pending, timeout=1., return_when=FIRST_COMPLETED)
                        for future in completed:
                            key = pending.pop(future)
                            row = future.result()
                            if key in done:
                                raise ValueError("Duplicate completed game")
                            rows.append(row)
                            done.add(key)
                            print(f"{utc_now()} completed={len(rows)} {key} {row['result']} "
                                  f"seconds={row['elapsed_seconds']:.2f}", flush=True)
                        if completed:
                            save(list(pending.values()))
                        elif time.perf_counter() - segment.get("last_save_tick", started) >= 15.:
                            save(list(pending.values()))
                            segment["last_save_tick"] = time.perf_counter()
                if report["status"] == "budget_exhausted":
                    break
                report["completed_blocks"] = block + 1
                if elapsed() >= args.min_hours * 3600:
                    report["status"] = "complete"
                    break
                block += 1
    except BaseException as exc:
        report["status"] = "interrupted" if isinstance(exc, KeyboardInterrupt) else "failed"
        report["error"] = repr(exc)
        report["traceback"] = traceback.format_exc()
        raise
    finally:
        contrasts = {
            "depth_vs_d1_material": [paired_contrast(rows, name, "d1_material", args.seed)
                                    for name in config["depth_sweep"] if name != "d1_material"],
            "evaluator_vs_material": [paired_contrast(rows, name, f"d{args.eval_depth}_material", args.seed)
                                      for name in config["evaluator_sweep"] if name != f"d{args.eval_depth}_material"]}
        if args.full_factorial:
            contrasts["evaluators_within_depth"] = {
                str(depth): [paired_contrast(rows, f"d{depth}_{evaluator}",
                                             f"d{depth}_material", args.seed)
                             for evaluator in args.evaluators if evaluator != "material"]
                for depth in args.depths}
            contrasts["depths_within_evaluator"] = {
                evaluator: [paired_contrast(rows, f"d{depth}_{evaluator}",
                                            f"d{args.depths[0]}_{evaluator}", args.seed)
                            for depth in args.depths[1:]]
                for evaluator in args.evaluators}
        report["contrasts"] = contrasts
        save([], True)
        print(f"Run ended: {report['status']}; {len(rows)} games", flush=True)


if __name__ == "__main__":
    main()
