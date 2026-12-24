"""Equal target wall time: random/rule continuation, flat/ISMCTS, no search.

Budgets are soft and tested between complete simulations; record actual timing
and overruns. The state-only rule control uses precisely the tail scorer and
is measured once per opponent/deal, not duplicated across timing targets.
"""
from __future__ import annotations
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import time

from sgs2v2.engine import Game
from sgs2v2.agents.probability.agent import HeuristicAgent
from sgs2v2.agents.rollout.timed import (TimedFlatRolloutAgent, TimedInformationSetMCTSAgent,
    TimedRuleGuidedFlatRolloutAgent, TimedRuleGuidedInformationSetMCTSAgent)
from experiments.evaluation.agent_tournament import make_agent, seat_seed
from experiments.evaluation.continuation_study.benchmark import COUNTS, OPPONENTS, RIVALS, SEEDS
from experiments.evaluation.monte_carlo_budget import paired_difference, _atomic_json
from experiments.evaluation import matched_runner

VARIANTS = ("flat_random", "flat_rule", "ismcts_random", "ismcts_rule")
LABELS = {"flat_random": "Flat / random", "flat_rule": "Flat / rule",
          "ismcts_random": "ISMCTS / random", "ismcts_rule": "ISMCTS / rule",
          "state_rule": "Rule only (no search)"}


def group_name(job):
    prefix = "state_rule" if job["variant"] == "state_rule" else f'{job["variant"]}/{job["seconds"]:g}s'
    return prefix + " vs " + job["opponent"]


def candidate(variant, seconds, horizon, seed):
    if variant == "state_rule":
        return HeuristicAgent(inference_mode="state_only")
    classes = {"flat_random": TimedFlatRolloutAgent, "flat_rule": TimedRuleGuidedFlatRolloutAgent,
               "ismcts_random": TimedInformationSetMCTSAgent, "ismcts_rule": TimedRuleGuidedInformationSetMCTSAgent}
    return classes[variant](seconds=seconds, horizon=horizon, seed=seed)


def make_jobs(pairs, seed_start, targets, opponents, models, horizon=128):
    profiles = [(v, float(t)) for v in VARIANTS for t in targets] + [("state_rule", 0.)]
    return [{"variant": v, "seconds": t, "opponent": opponent, "seed": seed_start + i,
             "candidate_team": team, "horizon": horizon, "models": str(Path(models).resolve()),
             "opponent_training_seed": SEEDS[i % 3] if opponent == "mappo" else None}
            for v, t in profiles for opponent in opponents for i in range(pairs) for team in (0, 1)]


def play(job):
    import torch
    torch.set_num_threads(1)
    game = Game(job["seed"])
    search = job["variant"] != "state_rule"
    agents = {}
    for seat, player in enumerate(game.players):
        if player["team"] == job["candidate_team"]:
            agents[seat] = candidate(job["variant"], job["seconds"], job["horizon"],
                                     seat_seed(job["seed"], "mc_wallclock_shared", seat))
        else:
            name = RIVALS[job["opponent"]]
            agents[seat] = make_agent(name, seat_seed(job["seed"], name, seat),
                                     Path(job["models"]), job["opponent_training_seed"])
    counts, continuation = Counter(), Counter()
    candidate_seconds = candidate_cpu = opponent_seconds = 0.
    candidate_decisions = opponent_decisions = decisions = 0
    choice_wall, choice_cpu, trace = [], [], []
    maximum_depth = 0
    tick = time.perf_counter()
    while not game.terminal:
        seat = game.current
        obs = game.observe(seat)
        policy = agents[seat]
        start, cpu_start = time.perf_counter(), time.process_time()
        action = policy.choose_action(obs)
        seconds, cpu = time.perf_counter() - start, time.process_time() - cpu_start
        if game.players[seat]["team"] == job["candidate_team"]:
            candidate_seconds += seconds
            candidate_cpu += cpu
            candidate_decisions += 1
            choice = len(obs["legal_actions"]) > 1
            counts["choice_decisions" if choice else "forced_decisions"] += 1
            if choice:
                counts["choice_root_actions"] += len(obs["legal_actions"])
                choice_wall.append(seconds)
                choice_cpu.append(cpu)
            if search:
                stat = policy.last_stats
                for key in COUNTS:
                    counts[key] += getattr(stat, key)
                continuation.update(getattr(policy, "last_continuation_counts", {}))
                maximum_depth = max(maximum_depth, stat.maximum_tree_depth)
                if choice and stat.simulations < 1:
                    raise RuntimeError("No completed simulation at a nonforced search decision")
                if not choice and stat.engine_steps:
                    raise RuntimeError("Forced decision consumed search work")
                if stat.budget_truncations:
                    raise RuntimeError("Unexpected engine-step cap in wall-clock experiment")
                diagnostics = policy.diagnostics()
            else:
                counts["root_actions"] += len(obs["legal_actions"])
                diagnostics = {"policy": "fixed_rule_state_only_no_search"}
            if len(trace) < 4:
                trace.append({"seat": seat, "phase": obs["phase"], "legal_actions": len(obs["legal_actions"]),
                    "action": action, "wall_seconds": seconds, "cpu_seconds": cpu, "diagnostics": diagnostics})
        else:
            opponent_seconds += seconds
            opponent_decisions += 1
        if action not in obs["legal_actions"]:
            raise RuntimeError("Illegal real-game action")
        game.step(action)
        decisions += 1
        if decisions > 10000:
            raise RuntimeError("Real-game safety cap, not a draw")
    result = "draw" if game.winner is None else "win" if game.winner == job["candidate_team"] else "loss"
    return {"group": group_name(job), "seed": job["seed"], "candidate_team": job["candidate_team"],
            "result": result, "score": {"win": 1., "draw": .5, "loss": 0.}[result],
            "candidate_seconds": candidate_seconds, "candidate_cpu_seconds": candidate_cpu,
            "candidate_decisions": candidate_decisions, "opponent_seconds": opponent_seconds,
            "opponent_decisions": opponent_decisions, "elapsed_seconds": time.perf_counter() - tick,
            "decisions": decisions, "turns": game.turn_count, "simulation_counts": dict(counts),
            "continuation_counts": dict(continuation), "choice_wall_seconds": choice_wall,
            "choice_cpu_seconds": choice_cpu, "maximum_tree_depth": maximum_depth,
            "first_decisions": trace, "opponent_training_seed": job["opponent_training_seed"]}


def audit(out, jobs):
    expected = {matched_runner.job_id(j): j for j in jobs}
    seen, groups = set(), defaultdict(list)
    for p in (Path(out) / "games").glob("*.json"):
        row = json.loads(p.read_text(encoding="utf-8"))
        key = row["job_id"]
        if key in seen or key not in expected or p.stem != key or row["job"] != expected[key]:
            raise ValueError("Duplicate or unexpected wall-clock job")
        j = expected[key]
        if (row["group"] != group_name(j) or row["seed"] != j["seed"]
            or row["candidate_team"] != j["candidate_team"]
            or row["opponent_training_seed"] != j["opponent_training_seed"]):
            raise ValueError("Result metadata mismatch")
        if row["score"] != {"win": 1., "draw": .5, "loss": 0.}[row["result"]]:
            raise ValueError("Score mismatch")
        c = Counter(row["simulation_counts"])
        if c["simulations"] != c["terminal_simulations"] + c["truncated_simulations"]:
            raise ValueError("Simulation accounting mismatch")
        if row["candidate_decisions"] != c["choice_decisions"] + c["forced_decisions"]:
            raise ValueError("Candidate decision mismatch")
        if row["decisions"] != row["candidate_decisions"] + row["opponent_decisions"]:
            raise ValueError("Total decision mismatch")
        wall, cpu = row["choice_wall_seconds"], row["choice_cpu_seconds"]
        if len(wall) != c["choice_decisions"] or len(cpu) != len(wall):
            raise ValueError("Timing record count mismatch")
        import math
        if any(not math.isfinite(x) or x < 0 for x in wall + cpu):
            raise ValueError("Invalid timing record")
        if sum(wall) > row["candidate_seconds"] + 1e-6 or sum(cpu) > row["candidate_cpu_seconds"] + 1e-6:
            raise ValueError("Timing totals mismatch")
        if j["variant"] == "state_rule":
            if c["engine_steps"] or c["simulations"] or row["continuation_counts"]:
                raise ValueError("No-search reference consumed simulations")
        else:
            if c["simulations"] < c["choice_decisions"] or c["budget_truncations"]:
                raise ValueError("Unfinished simulation or unexpected step-budget cutoff")
            tail = Counter(row["continuation_counts"])
            if j["variant"].endswith("_rule"):
                if tail["steps"] != tail["rule_choices"] + tail["forced"]:
                    raise ValueError("Continuation accounting mismatch")
                prefix = c["simulations"] if j["variant"].startswith("flat") else c["tree_selection_steps"]
                if tail["steps"] + prefix != c["engine_steps"]:
                    raise ValueError("Prefix/continuation work mismatch")
            elif tail:
                raise ValueError("Random reference used rule continuation")
        seen.add(key)
        groups[row["group"]].append(row)
    if seen != set(expected):
        raise ValueError("Missing wall-clock games")
    for part in groups.values():
        pairs = defaultdict(list)
        for row in part:
            pairs[row["seed"]].append(row["candidate_team"])
        if any(sorted(teams) != [0, 1] for teams in pairs.values()):
            raise ValueError("Incomplete team swap")
        if part[0]["job"]["opponent"] == "mappo":
            if Counter(r["opponent_training_seed"] for r in part) != {s: len(part) // 3 for s in SEEDS}:
                raise ValueError("Unbalanced frozen MAPPO seeds")
    result = {"status": "passed", "games": len(seen), "groups": len(groups),
              "complete_seed_pairs": len(seen) // 2}
    _atomic_json(Path(out) / "audit.json", result)
    return result


def analysis(out, summary, args):
    import numpy as np
    groups = defaultdict(list)
    for p in (out / "games").glob("*.json"):
        row = json.loads(p.read_text(encoding="utf-8"))
        groups[row["group"]].append(row)
    timings, contrasts = {}, {}
    for key, rows in groups.items():
        wall = [v for r in rows for v in r["choice_wall_seconds"]]
        cpu = [v for r in rows for v in r["choice_cpu_seconds"]]
        target = rows[0]["job"]["seconds"]
        counts = Counter()
        for row in rows:
            counts.update(row["simulation_counts"])
        n = counts["choice_decisions"]
        overruns = [max(0., v - target) for v in wall] if target else []
        timings[key] = {"choice_decisions": n, "mean_choice_wall_seconds": float(np.mean(wall)) if wall else None,
            "p95_choice_wall_seconds": float(np.quantile(wall, .95)) if wall else None,
            "max_choice_wall_seconds": max(wall) if wall else None,
            "mean_choice_cpu_seconds": float(np.mean(cpu)) if cpu else None,
            "target_seconds": target, "mean_overrun_seconds": float(np.mean(overruns)) if overruns else None,
            "p95_overrun_seconds": float(np.quantile(overruns, .95)) if overruns else None,
            "overrun_gt_10pct_fraction": sum(v > 1.1 * target for v in wall) / len(wall) if target and wall else None,
            "simulations_per_choice": counts["simulations"] / n if n else None,
            "terminal_fraction": counts["terminal_simulations"] / counts["simulations"] if counts["simulations"] else None,
            "choice_root_coverage": counts["visited_root_actions"] / counts["choice_root_actions"]
                if target and counts["choice_root_actions"] else None}
    if summary["status"] == "complete":
        def contrast(name, a, b, direction):
            row = paired_difference(groups[a], groups[b])
            row["direction"] = direction
            contrasts[name] = row
        for opponent in args.opponents:
            for seconds in args.targets:
                for method in ("flat", "ismcts"):
                    contrast(f"rule_minus_random/{method}/{seconds:g}s vs {opponent}",
                        f"{method}_rule/{seconds:g}s vs {opponent}", f"{method}_random/{seconds:g}s vs {opponent}",
                        "Rule tail minus random tail at identical target wall time")
                for v in VARIANTS:
                    contrast(f"search_minus_rule/{v}/{seconds:g}s vs {opponent}",
                        f"{v}/{seconds:g}s vs {opponent}", "state_rule vs " + opponent,
                        "Search minus identical state-only rule scorer without search")
    _atomic_json(out / "timing_diagnostics.json", timings)
    if contrasts:
        _atomic_json(out / "paired_differences.json", contrasts)
    return timings, contrasts


def figures(out, summary, args, timing):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "pdf.fonttype": 42})
    colors = {"flat_random": "#d27424", "flat_rule": "#b45591",
              "ismcts_random": "#32936f", "ismcts_rule": "#1d65a6"}
    fig, axes = plt.subplots(2, len(args.opponents), figsize=(4.2 * len(args.opponents), 6.5), squeeze=False)
    for col, opponent in enumerate(args.opponents):
        for v in VARIANTS:
            points = [(t, summary["summaries"].get(f"{v}/{t:g}s vs {opponent}")) for t in sorted(args.targets)]
            points = [(t, r) for t, r in points if r]
            if not points:
                continue
            xs = [t for t, r in points]
            ys = [100 * r["win_rate"] for t, r in points]
            axes[0, col].plot(xs, ys, "o-", color=colors[v], label=LABELS[v])
            if summary["status"] == "complete":
                low = [max(0., y - 100 * r["paired_win_95_ci"][0]) for y, (t, r) in zip(ys, points)]
                high = [max(0., 100 * r["paired_win_95_ci"][1] - y) for y, (t, r) in zip(ys, points)]
                axes[0, col].errorbar(xs, ys, yerr=[low, high], fmt="none", capsize=2, color=colors[v], alpha=.6)
            axes[1, col].plot(xs, [timing[f"{v}/{t:g}s vs {opponent}"]["mean_choice_wall_seconds"] for t, r in points],
                              "o-", color=colors[v])
        baseline = summary["summaries"].get("state_rule vs " + opponent)
        if baseline:
            axes[0, col].axhline(100 * baseline["win_rate"], color=".35", ls="--", label="Rule only")
        axes[0, col].set(title="vs " + opponent, ylim=(0, 100))
        axes[1, col].plot(sorted(args.targets), sorted(args.targets), "--", color=".55")
        axes[1, col].set_xlabel("Target wall time (s / choice)")
        for ax in axes[:, col]:
            ax.set_xscale("log", base=2)
            ax.set_xticks(sorted(args.targets), [f"{t:g}" for t in sorted(args.targets)])
            ax.grid(alpha=.2)
    axes[0, 0].set_ylabel("Win rate (%)")
    axes[1, 0].set_ylabel("Actual wall time (s / choice)")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    if handles:
        fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False)
    fig.suptitle("Wall-clock Monte Carlo comparison - " + summary["status"])
    fig.tight_layout(rect=(0, .10, 1, .97))
    for suffix in ("png", "pdf"):
        fig.savefig(out / ("wallclock_comparison." + suffix), dpi=200)
    plt.close(fig)


def report(out, summary, args, plot=False):
    timing, contrasts = analysis(out, summary, args)
    lines = ["# Soft wall-clock Monte Carlo comparison", "", f'Status: {summary["status"]}',
        f'Games: {summary["completed_games"]}/{summary["target_games"]}', "",
        "Soft budgets checked between complete simulations; minimum one per nonforced decision.",
        "Overruns and CPU times are reported; this is not a hard realtime guarantee.",
        "No-search control uses exactly the state-only fixed-rule tail scorer, with no artificial delay.",
        "Same deal seeds, team swaps and frozen model schedule; no actual opponent policy supplied.", "",
        "| Candidate | Games | Win rate | Actual s/choice | p95 s/choice | Sims/choice |", "|---|---:|---:|---:|---:|---:|"]
    for key, r in sorted(summary["summaries"].items()):
        t = timing[key]
        mean, p95, sims = [t[k] or 0. for k in ("mean_choice_wall_seconds", "p95_choice_wall_seconds", "simulations_per_choice")]
        lines.append(f'| {key} | {r["games"]} | {r["win_rate"]:.1%} | {mean:.4f} | {p95:.4f} | {sims:.1f} |')
    if contrasts:
        lines += ["", "| Contrast | Win-rate difference | Paired 95% interval |", "|---|---:|---:|"]
        for key, row in sorted(contrasts.items()):
            lo, hi = row["paired_ci95"]
            lines.append(f'| {key} | {row["win_rate_difference"]:+.1%} | {lo:+.1%} to {hi:+.1%} |')
    lines += ["", "Multiple contrasts are exploratory; no multiplicity correction or all-training-seed guarantee.",
              "Interim completed games can be biased by unfinished slow games. Engine work and CPU/wall time differ.",
              "Wall-clock budgets are hardware/load dependent and need not reproduce exact actions on resume."]
    (out / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    if plot and summary["summaries"]:
        figures(out, summary, args, timing)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--models", type=Path, required=True)
    parser.add_argument("--pairs", type=int, default=54)
    parser.add_argument("--seed", type=int, default=106300000)
    parser.add_argument("--targets", type=float, nargs="+", default=[.25, .5, 1.])
    parser.add_argument("--opponents", nargs="+", choices=OPPONENTS, default=list(OPPONENTS))
    parser.add_argument("--horizon", type=int, default=128)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    import math
    if min(args.pairs, args.horizon, args.workers) <= 0 or args.pairs % 3:
        parser.error("Positive counts and pairs divisible by three required")
    if any(not math.isfinite(t) or t <= 0 for t in args.targets):
        parser.error("Positive finite wall-time targets required")
    if len(set(args.targets)) != len(args.targets) or len(set(args.opponents)) != len(args.opponents):
        parser.error("No duplicate targets or opponents")
    args.out, args.models = args.out.resolve(), args.models.resolve()
    models = {}
    if "mappo" in args.opponents:
        for seed in SEEDS:
            p = args.models / f"centralized_seed{seed}.pt"
            models[p.name] = hashlib.sha256(p.read_bytes()).hexdigest()
    config = {"pairs": args.pairs, "seed": args.seed, "targets": args.targets, "opponents": args.opponents,
        "horizon": args.horizon, "workers": args.workers, "model_sha256": models,
        "variants": list(VARIANTS) + ["state_rule"], "minimum_simulations": 1,
        "budget": "Soft wall time, complete simulation boundaries; record actual overruns and CPU time",
        "reference": "Identical HeuristicAgent defaults/state_only, measured once per opponent/deal, no delay",
        "selection": "Predeclared before pilot; no tuning on pilot wins", "machine_load": "six local workers, seeded shuffled job order"}
    last = [0.]
    original = matched_runner.atomic_json
    def reporting_write(path, data):
        _atomic_json(path, data)
        if Path(path).name == "summary.json":
            tick = time.perf_counter()
            plot = data["status"] == "complete" or tick - last[0] > 180
            report(args.out, data, args, plot=plot)
            if plot:
                last[0] = tick
    matched_runner.atomic_json = reporting_write
    jobs = make_jobs(args.pairs, args.seed, args.targets, args.opponents, args.models, args.horizon)
    try:
        matched_runner.run_matched(args.out, config, jobs, play, args.workers, args.resume)
        audit(args.out, jobs)
    finally:
        matched_runner.atomic_json = original


if __name__ == "__main__":
    main()
