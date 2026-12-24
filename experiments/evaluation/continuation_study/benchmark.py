"""Paired random-versus-rule continuation ablation, without opponent access.

The only within-method intervention is the tree-external continuation policy.
Same engine-step work caps are NOT equal wall-clock compute; report both.
"""
from __future__ import annotations
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import time

from sgs2v2.engine import Game
from sgs2v2.agents.mcts.agent import InformationSetMCTSAgent
from sgs2v2.agents.mcts.guided import RuleGuidedInformationSetMCTSAgent
from sgs2v2.agents.rollout.budgeted import BudgetedFlatRolloutAgent
from sgs2v2.agents.rollout.guided import RuleGuidedFlatRolloutAgent
from experiments.evaluation.agent_tournament import make_agent, seat_seed
from experiments.evaluation.monte_carlo_budget import paired_difference, _atomic_json
from experiments.evaluation import matched_runner

METHODS = ("flat", "ismcts")
POLICIES = ("random", "rule")
OPPONENTS = ("rule", "minimax", "mappo")
RIVALS = {"rule": "belief_fixed", "minimax": "search_d2", "mappo": "mappo_global"}
SEEDS = (11, 22, 33)
COUNTS = ("engine_steps", "simulations", "terminal_simulations", "truncated_simulations",
          "horizon_truncations", "budget_truncations", "tree_nodes", "tree_edges",
          "tree_selection_steps", "root_actions", "visited_root_actions")


def group_name(job):
    return f'{job["method"]}/{job["continuation"]}/{job["budget"]} vs {job["opponent"]}'


def candidate(method, policy, **kwargs):
    classes = {("flat", "random"): BudgetedFlatRolloutAgent,
               ("flat", "rule"): RuleGuidedFlatRolloutAgent,
               ("ismcts", "random"): InformationSetMCTSAgent,
               ("ismcts", "rule"): RuleGuidedInformationSetMCTSAgent}
    return classes[method, policy](**kwargs)


def make_jobs(pairs, seed_start, budgets, opponents, models, horizon=128):
    return [{"method": method, "continuation": policy, "budget": budget,
             "opponent": opponent, "seed": seed_start + i, "candidate_team": team,
             "horizon": horizon, "models": str(Path(models).resolve()),
             "opponent_training_seed": SEEDS[i % 3] if opponent == "mappo" else None}
            for method in METHODS for policy in POLICIES for budget in budgets
            for opponent in opponents for i in range(pairs) for team in (0, 1)]


def play(job):
    import torch
    torch.set_num_threads(1)
    game = Game(job["seed"])
    agents = {}
    for seat, player in enumerate(game.players):
        if player["team"] == job["candidate_team"]:
            agents[seat] = candidate(job["method"], job["continuation"],
                budget=job["budget"], horizon=job["horizon"],
                seed=seat_seed(job["seed"], "mc_budget_shared", seat))
        else:
            name = RIVALS[job["opponent"]]
            agents[seat] = make_agent(name, seat_seed(job["seed"], name, seat),
                                     Path(job["models"]), job["opponent_training_seed"])
    counts = Counter()
    continuation_counts = Counter()
    candidate_seconds = opponent_seconds = 0.
    candidate_decisions = opponent_decisions = decisions = 0
    trace = []
    maximum_depth = 0
    tick = time.perf_counter()
    while not game.terminal:
        seat = game.current
        obs = game.observe(seat)
        agent = agents[seat]
        start = time.perf_counter()
        action = agent.choose_action(obs)
        seconds = time.perf_counter() - start
        if game.players[seat]["team"] == job["candidate_team"]:
            candidate_seconds += seconds
            candidate_decisions += 1
            stat = agent.last_stats
            for key in COUNTS:
                counts[key] += getattr(stat, key)
            continuation_counts.update(getattr(agent, "last_continuation_counts", {}))
            maximum_depth = max(maximum_depth, stat.maximum_tree_depth)
            choice = len(obs["legal_actions"]) > 1
            counts["choice_decisions" if choice else "forced_decisions"] += 1
            if choice:
                counts["choice_root_actions"] += len(obs["legal_actions"])
            if stat.engine_steps != (job["budget"] if choice else 0):
                raise RuntimeError("Unequal simulation-step work budget")
            if len(trace) < 4:
                trace.append({"seat": seat, "phase": obs["phase"],
                    "legal_actions": len(obs["legal_actions"]), "action": action,
                    "stats": agent.diagnostics(), "root_scores": agent.last_scores})
        else:
            opponent_seconds += seconds
            opponent_decisions += 1
        if action not in obs["legal_actions"]:
            raise RuntimeError("Illegal real-game action")
        game.step(action)
        decisions += 1
        if decisions > 10000:
            raise RuntimeError("Real-game decision safety cap, not a draw")
    result = "draw" if game.winner is None else "win" if game.winner == job["candidate_team"] else "loss"
    return {"group": group_name(job), "seed": job["seed"], "candidate_team": job["candidate_team"],
            "result": result, "score": {"win": 1., "draw": .5, "loss": 0.}[result],
            "candidate_seconds": candidate_seconds, "candidate_decisions": candidate_decisions,
            "opponent_seconds": opponent_seconds, "opponent_decisions": opponent_decisions,
            "elapsed_seconds": time.perf_counter() - tick, "decisions": decisions,
            "turns": game.turn_count, "simulation_counts": dict(counts),
            "continuation_counts": dict(continuation_counts), "first_decisions": trace,
            "maximum_tree_depth": maximum_depth,
            "opponent_training_seed": job["opponent_training_seed"]}


def audit(out, jobs):
    expected = {matched_runner.job_id(j): j for j in jobs}
    seen = set()
    groups = defaultdict(list)
    for path in (Path(out) / "games").glob("*.json"):
        row = json.loads(path.read_text(encoding="utf-8"))
        key = row["job_id"]
        if key in seen or key not in expected or row["job"] != expected[key] or path.stem != key:
            raise ValueError("Duplicate or unexpected continuation job")
        job = expected[key]
        if (row["group"] != group_name(job) or row["seed"] != job["seed"]
                or row["candidate_team"] != job["candidate_team"]
                or row["opponent_training_seed"] != job["opponent_training_seed"]):
            raise ValueError("Job and result metadata mismatch")
        if row["score"] != {"win": 1., "draw": .5, "loss": 0.}[row["result"]]:
            raise ValueError("Result and score mismatch")
        c = row["simulation_counts"]
        if c["engine_steps"] != c["choice_decisions"] * job["budget"]:
            raise ValueError("Simulation-step budget mismatch")
        if c["simulations"] != c["terminal_simulations"] + c["truncated_simulations"]:
            raise ValueError("Simulation termination accounting mismatch")
        if row["candidate_decisions"] != c["choice_decisions"] + c.get("forced_decisions", 0):
            raise ValueError("Real decision accounting mismatch")
        if row["decisions"] != row["candidate_decisions"] + row["opponent_decisions"]:
            raise ValueError("Total decision accounting mismatch")
        tail = row["continuation_counts"]
        if job["continuation"] == "rule":
            if tail.get("steps", 0) != tail.get("rule_choices", 0) + tail.get("forced", 0):
                raise ValueError("Rule continuation accounting mismatch")
            prefix = c["simulations"] if job["method"] == "flat" else c["tree_selection_steps"]
            if tail.get("steps", 0) + prefix != c["engine_steps"]:
                raise ValueError("Tree/prefix and continuation work mismatch")
        elif tail:
            raise ValueError("Random reference unexpectedly used guided continuation")
        seen.add(key)
        groups[row["group"]].append(row)
    if seen != set(expected):
        raise ValueError("Missing continuation games")
    for part in groups.values():
        pairs = defaultdict(list)
        for row in part:
            pairs[row["seed"]].append(row["candidate_team"])
        if any(sorted(teams) != [0, 1] for teams in pairs.values()):
            raise ValueError("Incomplete team-swap pair")
        if part[0]["job"]["opponent"] == "mappo":
            if Counter(row["opponent_training_seed"] for row in part) != {seed: len(part) // 3 for seed in SEEDS}:
                raise ValueError("Unbalanced frozen opponent model seeds")
    result = {"status": "passed", "games": len(seen), "groups": len(groups),
              "complete_seed_pairs": len(seen) // 2}
    _atomic_json(Path(out) / "audit.json", result)
    return result


def figures(out, summary, args):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "pdf.fonttype": 42})
    colors = {"random": "#d27424", "rule": "#1d65a6"}
    for method in METHODS:
        fig, axes = plt.subplots(2, len(args.opponents), squeeze=False,
                                 figsize=(4.1 * len(args.opponents), 6))
        for col, opponent in enumerate(args.opponents):
            for policy in POLICIES:
                points = [(b, summary["summaries"].get(f"{method}/{policy}/{b} vs {opponent}"))
                          for b in sorted(args.budgets)]
                points = [(b, r) for b, r in points if r]
                if not points:
                    continue
                xs = [b for b, r in points]
                ys = [r["win_rate"] * 100 for b, r in points]
                axes[0, col].plot(xs, ys, "o-", color=colors[policy], label=policy.capitalize() + " tail")
                if summary["status"] == "complete" and all(r.get("paired_win_95_ci") for b, r in points):
                    low = [max(0., y - 100 * r["paired_win_95_ci"][0]) for y, (b, r) in zip(ys, points)]
                    high = [max(0., 100 * r["paired_win_95_ci"][1] - y) for y, (b, r) in zip(ys, points)]
                    axes[0, col].errorbar(xs, ys, yerr=[low, high], fmt="none", capsize=3, color=colors[policy])
                axes[1, col].plot(xs, [1000 * r["seconds_per_candidate_decision"] for b, r in points],
                                  "o-", color=colors[policy])
            axes[0, col].set(title="vs " + opponent, ylim=(0, 100))
            axes[1, col].set_xlabel("Simulated decision budget")
            for ax in axes[:, col]:
                ax.set_xscale("log", base=2)
                ax.set_xticks(sorted(args.budgets), [str(b) for b in sorted(args.budgets)])
                ax.grid(alpha=.2)
        axes[0, 0].set_ylabel("Win rate (%)")
        axes[1, 0].set_ylabel("Decision time (ms)")
        axes[0, -1].legend(frameon=False)
        fig.suptitle(method.upper() + (" - complete" if summary["status"] == "complete" else " - interim"))
        fig.tight_layout()
        for suffix in ("png", "pdf"):
            fig.savefig(Path(out) / f"{method}_continuation.{suffix}", dpi=200)
        plt.close(fig)


def report(out, summary, args, plot=False):
    lines = ["# Monte Carlo continuation ablation", "", f'Status: {summary["status"]}',
             f'Games: {summary["completed_games"]}/{summary["target_games"]}', "",
             "Only the continuation policy changes within each method/budget comparison.",
             "All simulated seats use the fixed-rule state-only scorer in the guided tail.",
             "No actual opponent policy or true hidden cards are supplied to candidates.",
             "Equal engine steps do not imply equal wall time. No configuration tuning on these games.", "",
             "| Candidate | Games | Win rate | ms/decision |", "|---|---:|---:|---:|"]
    for key, r in sorted(summary["summaries"].items()):
        lines.append(f'| {key} | {r["games"]} | {r["win_rate"]:.1%} | {1000*r["seconds_per_candidate_decision"]:.2f} |')
    if summary["status"] == "complete":
        groups = defaultdict(list)
        for path in (out / "games").glob("*.json"):
            row = json.loads(path.read_text(encoding="utf-8"))
            groups[row["group"]].append(row)
        contrasts = {}
        for method in METHODS:
            for budget in args.budgets:
                for opponent in args.opponents:
                    a = groups[f"{method}/rule/{budget} vs {opponent}"]
                    b = groups[f"{method}/random/{budget} vs {opponent}"]
                    contrast = paired_difference(a, b)
                    contrast["direction"] = "Rule tail minus random tail; paired deal seeds, swapped teams and frozen opponents"
                    contrasts[f"{method}/{budget} vs {opponent}"] = contrast
        _atomic_json(out / "paired_differences.json", contrasts)
        lines += ["", "| Method / opponent | Win-rate difference | Paired 95% interval |", "|---|---:|---:|"]
        for key, row in contrasts.items():
            lo, hi = row["paired_ci95"]
            lines.append(f'| {key} | {row["win_rate_difference"]:+.1%} | {lo:+.1%} to {hi:+.1%} |')
        lines += ["", "Intervals condition on the fixed three-model population, not all training seeds.",
                  "Multiple contrasts are exploratory; empirical bootstrap degeneracy is not certainty."]
    else:
        lines += ["", "Interim completed games may be biased by unfinished slow games; final paired intervals pending."]
    (out / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    if plot and summary["summaries"]:
        figures(out, summary, args)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--models", type=Path, required=True)
    parser.add_argument("--pairs", type=int, default=54)
    parser.add_argument("--seed", type=int, default=106100000)
    parser.add_argument("--budgets", type=int, nargs="+", default=[1024, 4096])
    parser.add_argument("--horizon", type=int, default=128)
    parser.add_argument("--opponents", nargs="+", choices=OPPONENTS, default=list(OPPONENTS))
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if min(args.pairs, args.horizon, args.workers, *args.budgets) <= 0 or args.pairs % 3:
        parser.error("Positive counts and pairs divisible by three required")
    if len(set(args.budgets)) != len(args.budgets) or len(set(args.opponents)) != len(args.opponents):
        parser.error("No duplicate budgets or opponents")
    args.out = args.out.resolve()
    args.models = args.models.resolve()
    model_hashes = {}
    if "mappo" in args.opponents:
        for seed in SEEDS:
            path = args.models / f"centralized_seed{seed}.pt"
            model_hashes[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    config = {"pairs": args.pairs, "seed": args.seed, "budgets": args.budgets,
              "horizon": args.horizon, "opponents": args.opponents, "methods": METHODS,
              "continuations": POLICIES, "model_sha256": model_hashes, "workers": args.workers,
              "work_unit": "Exact simulated explicit engine decisions; zero on forced real decisions",
              "rule_tail": "HeuristicAgent defaults, state_only, own sampled hand and public state only",
              "model_schedule": "11/22/33 cyclic, identical across policies, budgets, methods and team swaps",
              "unchanged": "Posterior, horizon, material leaf score, flat allocation and UCT sqrt(2)",
              "selection": "Predeclared final comparison; no tuning or selecting winners on pilot results"}
    # JSON normalizes tuples to lists; keep resume settings identical in memory.
    config = json.loads(json.dumps(config))
    last = [0.]
    original_writer = matched_runner.atomic_json
    def reporting_write(path, data):
        _atomic_json(path, data)
        if Path(path).name == "summary.json":
            now = time.perf_counter()
            plot = data["status"] == "complete" or now - last[0] > 180
            report(args.out, data, args, plot)
            if plot:
                last[0] = now
    matched_runner.atomic_json = reporting_write
    jobs = make_jobs(args.pairs, args.seed, args.budgets, args.opponents, args.models, args.horizon)
    try:
        matched_runner.run_matched(args.out, config, jobs, play, args.workers, args.resume)
        audit(args.out, jobs)
    finally:
        matched_runner.atomic_json = original_writer


if __name__ == "__main__":
    main()
