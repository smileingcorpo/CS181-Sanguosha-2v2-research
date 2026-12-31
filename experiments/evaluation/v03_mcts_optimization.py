"""Predeclared v0.3 ISMCTS optimization study.

The study keeps the information boundary and engine-step budget fixed while
separating two practical changes:

* tree-external continuation: uniform legal actions versus the existing
  observation-only fixed-rule continuation;
* root action allocation: uniform UCT versus an observation-only fixed-rule prior;
* nonterminal leaf evaluator: the historical material evaluator versus the
  existing tactical evaluator.

The original ``InformationSetMCTSAgent`` is not modified. Every pair contains
two games with swapped candidate teams, and every completed pair is checkpointed
to disk so the study can resume after interruption.
"""
from __future__ import annotations

from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from copy import deepcopy
from pathlib import Path
import argparse
import hashlib
import json
import os
import random
import time

from sgs2v2.engine import Game
from sgs2v2.agents.baselines.fixed import FixedRuleAgent
from sgs2v2.agents.mcts.agent import InformationSetMCTSAgent
from sgs2v2.agents.mcts.enhanced import EnhancedInformationSetMCTSAgent
from sgs2v2.agents.mcts.guided import RuleGuidedInformationSetMCTSAgent
from sgs2v2.agents.probability.structured_fixed import (
    StructuralParams,
    StructuredProbabilityFixedAgent,
)


VARIANTS = {
    "random_material": {
        "class": "InformationSetMCTSAgent",
        "continuation": "uniform_random",
        "evaluator": "material",
    },
    "rule_material": {
        "class": "RuleGuidedInformationSetMCTSAgent",
        "continuation": "fixed_rule_state_only",
        "evaluator": "material",
        "root_prior_strength": 0.0,
    },
    "prior_rule_material": {
        "class": "RuleGuidedInformationSetMCTSAgent",
        "continuation": "fixed_rule_state_only",
        "evaluator": "material",
        "root_prior_strength": 1.0,
    },
    "rule_tactical": {
        "class": "RuleGuidedInformationSetMCTSAgent",
        "continuation": "fixed_rule_state_only",
        "evaluator": "tactical",
        "root_prior_strength": 0.0,
    },
}
FOCUSED_VARIANTS = {
    **VARIANTS,
    "enhanced": {
        "class": "EnhancedInformationSetMCTSAgent",
        "continuation": "fixed_rule_fast",
        "evaluator": "material_judgment",
        "root_prior_strength": 1.0,
        "deductive": True,
        "prior_ordered_expansion": True,
    },
}
CONTRASTS = (
    ("rule_material", "random_material"),
    ("prior_rule_material", "random_material"),
    ("rule_tactical", "random_material"),
    ("rule_tactical", "rule_material"),
    ("prior_rule_material", "rule_material"),
    ("enhanced", "prior_rule_material"),
)
OPPONENTS = ("fixed", "probability")
DEFAULT_BUDGETS = (1024, 4096, 16384)


def atomic_json(path: Path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, ensure_ascii=True, allow_nan=False)
        handle.flush()
        os.fsync(handle.fileno())
    temporary.replace(path)


def source_hashes(root: Path):
    paths = [root / "experiments/evaluation/v03_mcts_optimization.py",
             *root.joinpath("sgs2v2").rglob("*.py")]
    result = {}
    for path in paths:
        if not path.exists():
            raise FileNotFoundError(path)
        result[str(path.relative_to(root)).replace("\\", "/")] = hashlib.sha256(
            path.read_bytes()
        ).hexdigest()
    return result


def policy_seed(seed: int, name: str, seat: int):
    raw = f"v03_mcts_optimization:{seed}:{name}:{seat}".encode()
    return int.from_bytes(hashlib.sha256(raw).digest()[:8], "little")


def make_candidate(name: str, budget: int, seed: int, horizon: int = 128):
    config = FOCUSED_VARIANTS[name]
    cls = {"InformationSetMCTSAgent": InformationSetMCTSAgent,
           "RuleGuidedInformationSetMCTSAgent": RuleGuidedInformationSetMCTSAgent,
           "EnhancedInformationSetMCTSAgent": EnhancedInformationSetMCTSAgent}[config["class"]]
    options = {key: config[key] for key in ("deductive", "prior_ordered_expansion")
               if key in config}
    return cls(budget=budget, horizon=horizon, seed=seed,
               evaluator=config["evaluator"],
               root_prior_strength=config.get("root_prior_strength", 0.0), **options)


def make_opponent(name: str, seed: int):
    if name == "fixed":
        return FixedRuleAgent()
    if name == "probability":
        params = StructuralParams(
            corrected=True,
            open_candidates=True,
            joint_order=False,
            overflow=True,
        )
        return StructuredProbabilityFixedAgent(params, samples=32, seed=seed)
    raise ValueError(f"Unknown opponent: {name}")


def play_game(group: dict, seed: int, candidate_team: int):
    variant = group["variant"]
    opponent = group["opponent"]
    budget = group["budget"]
    game = Game(seed, ruleset="v0.3")
    expected_cards = dict(game.card_counts)
    agents = {}
    for seat, player in enumerate(game.players):
        if player["team"] == candidate_team:
            agents[seat] = make_candidate(
                variant, budget, policy_seed(seed, "mcts_shared", seat), group.get("horizon", 128)
            )
        else:
            agents[seat] = make_opponent(
                opponent, policy_seed(seed, opponent, seat)
            )

    decisions = 0
    candidate_decisions = 0
    candidate_choice_decisions = 0
    candidate_seconds = 0.0
    candidate_stats = Counter()
    max_depth = 0
    trace = []
    started = time.perf_counter()

    while not game.terminal:
        seat = game.current
        observation = game.observe(seat)
        if any(player["hand"] is not None for player in observation["players"]
               if player["seat"] != seat):
            raise AssertionError("private hand leaked through the observation")
        agent = agents[seat]
        tick = time.perf_counter()
        action = agent.choose_action(observation)
        elapsed = time.perf_counter() - tick
        is_candidate = game.players[seat]["team"] == candidate_team
        if is_candidate:
            candidate_decisions += 1
            candidate_seconds += elapsed
            stats = agent.last_stats
            candidate_stats.update({
                name: getattr(stats, name)
                for name in (
                    "engine_steps", "simulations", "terminal_simulations",
                    "truncated_simulations", "horizon_truncations",
                    "budget_truncations", "tree_nodes", "tree_edges",
                    "tree_selection_steps", "root_actions",
                    "visited_root_actions",
                )
            })
            max_depth = max(max_depth, stats.maximum_tree_depth)
            if len(observation["legal_actions"]) > 1:
                candidate_choice_decisions += 1
                if stats.engine_steps != budget:
                    raise AssertionError("choice decision did not consume budget")
            elif stats.engine_steps:
                raise AssertionError("forced decision consumed search budget")
            if len(trace) < 4:
                trace.append({
                    "seat": seat,
                    "phase": observation["phase"],
                    "legal_actions": len(observation["legal_actions"]),
                    "action": deepcopy(action),
                    "diagnostics": agent.diagnostics(),
                })
        if action not in observation["legal_actions"]:
            raise AssertionError("agent emitted an illegal action")
        game.step(action)
        decisions += 1
        if game.card_conservation() != expected_cards:
            raise AssertionError("card conservation failed")
        if decisions > 10000:
            raise RuntimeError("decision safety cap exceeded")

    result = "draw" if game.winner is None else (
        "win" if game.winner == candidate_team else "loss"
    )
    return {
        "seed": seed,
        "candidate_team": candidate_team,
        "result": result,
        "score": {"win": 1.0, "draw": 0.5, "loss": 0.0}[result],
        "turns": game.turn_count,
        "decisions": decisions,
        "candidate_decisions": candidate_decisions,
        "candidate_choice_decisions": candidate_choice_decisions,
        "candidate_seconds": candidate_seconds,
        "elapsed_seconds": time.perf_counter() - started,
        "candidate_stats": dict(candidate_stats),
        "maximum_tree_depth": max_depth,
        "first_decisions": trace,
        "checks": {
            "legal_actions": True,
            "card_conservation": True,
            "private_observation_boundary": True,
            "exact_choice_budget": True,
        },
    }


def play_pair(job):
    group, seed = job
    rows = [play_game(group, seed, team) for team in (0, 1)]
    return {"group": group["id"], "seed": seed, "group_config": group, "rows": rows}


def audit_pair(value, group, seed):
    if (value.get("group") != group["id"] or value.get("seed") != seed
            or value.get("group_config") != group):
        raise ValueError("pair identity mismatch")
    rows = value.get("rows", [])
    if [row.get("candidate_team") for row in rows] != [0, 1]:
        raise ValueError("pair must contain both swapped team assignments")
    for row in rows:
        scores = {"win": 1.0, "loss": 0.0, "draw": 0.5}
        if (row.get("seed") != seed or row.get("result") not in scores
                or row.get("score") != scores[row["result"]]):
            raise ValueError("invalid game seed or result/score")
        checks = row.get("checks", {})
        if not all(checks.get(name) is True for name in (
                "legal_actions", "card_conservation", "private_observation_boundary",
                "exact_choice_budget")):
            raise ValueError("pair is missing an execution audit")
        stats = row.get("candidate_stats", {})
        if stats.get("engine_steps") != row.get("candidate_choice_decisions", 0) * group["budget"]:
            raise ValueError("choice budget mismatch")
        if stats.get("simulations", 0) != (
                stats.get("terminal_simulations", 0) + stats.get("truncated_simulations", 0)):
            raise ValueError("simulation accounting mismatch")


def groups(budgets, variants=VARIANTS, horizon=128):
    return [
        {
            "id": f"{variant}_b{budget}_vs_{opponent}",
            "variant": variant,
            "budget": budget,
            "opponent": opponent,
            "horizon": horizon,
        }
        for variant in variants
        for budget in budgets
        for opponent in OPPONENTS
    ]


def bootstrap(values, seed, rounds=5000):
    if not values:
        return [None, None]
    rng = random.Random(seed)
    means = sorted(
        sum(rng.choice(values) for _ in values) / len(values)
        for _ in range(rounds)
    )
    return [means[int(rounds * 0.025)], means[int(rounds * 0.975) - 1]]


def stable_seed(text: str) -> int:
    return int.from_bytes(hashlib.sha256(text.encode()).digest()[:8], "little")


def summarize(records, plan, complete):
    result = []
    for group in plan:
        blocks = [r for r in records if r["group"] == group["id"]]
        rows = [row for block in blocks for row in block["rows"]]
        counts = Counter(row["result"] for row in rows)
        pair_scores = [sum(row["score"] for row in block["rows"]) / 2
                       for block in blocks]
        win_blocks = [sum(row["result"] == "win" for row in block["rows"]) / 2
                      for block in blocks]
        result.append({
            **group,
            "games": len(rows),
            "seed_pairs": len(blocks),
            "wins": counts["win"],
            "draws": counts["draw"],
            "losses": counts["loss"],
            "win_rate": counts["win"] / len(rows) if rows else None,
            "score_rate": sum(row["score"] for row in rows) / len(rows) if rows else None,
            "paired_win_bootstrap95": (bootstrap(win_blocks, stable_seed(group["id"]))
                                       if complete else [None, None]),
            "paired_score_bootstrap95": bootstrap(
                pair_scores, stable_seed(group["id"] + ":score")
            ) if complete else [None, None],
            "average_turns": sum(row["turns"] for row in rows) / len(rows) if rows else None,
            "candidate_ms_per_decision": (
                1000 * sum(row["candidate_seconds"] for row in rows)
                / max(1, sum(row["candidate_decisions"] for row in rows))
            ),
            "average_tree_depth": (
                sum(row["maximum_tree_depth"] for row in rows) / len(rows)
                if rows else None
            ),
        })
    paired_differences = []
    ids = {(g["variant"], g["budget"], g["opponent"]): g["id"] for g in plan}
    blocks = {gid: {} for gid in ids.values()}
    for record in records:
        blocks[record["group"]][record["seed"]] = sum(row["score"] for row in record["rows"]) / 2
    for budget in sorted({row["budget"] for row in plan}):
        for opponent in OPPONENTS:
            for candidate, reference in CONTRASTS:
                cand_id = ids.get((candidate, budget, opponent))
                ref_id = ids.get((reference, budget, opponent))
                if cand_id is None or ref_id is None:
                    continue
                cand_blocks, ref_blocks = blocks[cand_id], blocks[ref_id]
                common = sorted(cand_blocks.keys() & ref_blocks.keys())
                deltas = [cand_blocks[seed] - ref_blocks[seed] for seed in common]
                paired_differences.append({
                    "contrast": f"{candidate} - {reference}, budget={budget}, opponent={opponent}",
                    "seed_pairs": len(common),
                    "mean_score_difference": sum(deltas) / len(deltas) if deltas else None,
                    "paired_bootstrap95": bootstrap(
                        deltas, stable_seed(f"{candidate}:{reference}:{budget}:{opponent}"),
                    ) if complete else [None, None],
                })
    return {
        "status": "complete" if complete else "running",
        "ruleset": "v0.3",
        "groups": result,
        "paired_differences": paired_differences,
        "completed_games": sum(item["games"] for item in result),
    }


def write_report(out: Path, summary: dict):
    lines = [
        "# v0.3 MCTS optimization study",
        "",
        "Variants share the horizon, engine-step budgets, seeds, and opponent definitions.",
        "Enhanced vs prior-rule is a comparison of complete policies, not a single-factor ablation.",
        "Each listed result contains paired games with candidate teams swapped.",
        "",
        "| Variant / budget / opponent | Games | Win rate | Score rate | ms / decision | Max tree depth |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for row in sorted(summary["groups"], key=lambda item: item["id"]):
        lines.append(
            f"| {row['id']} | {row['games']} | "
            f"{row['win_rate']:.1%} | {row['score_rate']:.1%} | "
            f"{row['candidate_ms_per_decision']:.2f} | "
            f"{row['average_tree_depth']:.2f} |"
            if row["games"] else f"| {row['id']} | 0 | pending | pending | pending | pending |"
        )
    lines += [
        "",
        "| Paired contrast (score rate) | Seed pairs | Difference | Paired 95% interval |",
        "|---|---:|---:|---:|",
    ]
    for row in summary["paired_differences"]:
        interval = row["paired_bootstrap95"]
        if row["mean_score_difference"] is None:
            lines.append(f"| {row['contrast']} | 0 | pending | pending |")
        else:
            lines.append(
                f"| {row['contrast']} | {row['seed_pairs']} | "
                f"{row['mean_score_difference']:+.1%} | "
                + (f"{interval[0]:+.1%} to {interval[1]:+.1%} |"
                   if interval[0] is not None else "pending |")
            )
    lines += [
        "",
        "`random_material` is the unchanged historical ISMCTS baseline.",
        "`rule_material` changes only the tree-external continuation to the existing state-only fixed rule.",
        "`prior_rule_material` adds a root prior from the existing fixed-rule scorer.",
        "`rule_tactical` uses the existing tactical positional evaluator at nonterminal cutoffs.",
        "`enhanced` combines deductive beliefs, a blended root prior with ordered expansion, "
        "fast fixed-rule continuation, and a judgment-aware cutoff evaluator.",
        "The prior is applied only at the root using the root player's observation; deeper nodes have no private-information prior.",
        "No test-set model or parameter selection is performed by this runner.",
    ]
    (out / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    if (summary["status"] != "complete"
            or any(row["seed_pairs"] < 10 for row in summary["groups"])):
        return
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    colors = {
        "random_material": "#3f78a8",
        "rule_material": "#d07a28",
        "prior_rule_material": "#b64d59",
        "rule_tactical": "#39876a",
        "enhanced": "#6956a6",
    }
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), sharey=True)
    for axis, opponent in zip(axes, OPPONENTS):
        for variant, label in (
            ("random_material", "Random rollout"),
            ("rule_material", "Rule rollout"),
            ("prior_rule_material", "Rule rollout + root prior"),
            ("rule_tactical", "Rule rollout + tactical leaf"),
            ("enhanced", "Enhanced ISMCTS"),
        ):
            rows = [r for r in summary["groups"]
                    if r["opponent"] == opponent and r["variant"] == variant]
            if not rows:
                continue
            rows.sort(key=lambda r: r["budget"])
            x = [r["budget"] for r in rows]
            y = [r["score_rate"] for r in rows]
            lo = [r["paired_score_bootstrap95"][0] for r in rows]
            hi = [r["paired_score_bootstrap95"][1] for r in rows]
            errors = [[max(0., value - lower) for value, lower in zip(y, lo)],
                      [max(0., upper - value) for value, upper in zip(y, hi)]]
            axis.errorbar(x, y, yerr=errors, marker="o", linewidth=2,
                          capsize=3, color=colors[variant], label=label)
        axis.set_xscale("log", base=2)
        axis.set_xticks(sorted({r["budget"] for r in summary["groups"]}))
        axis.set_xticklabels([str(x) for x in sorted({r["budget"] for r in summary["groups"]})])
        axis.set_title("Fixed-rule opponent" if opponent == "fixed" else "Probability opponent")
        axis.set_xlabel("Simulated engine decisions / real choice")
        axis.grid(alpha=.25)
    axes[0].set_ylabel("Team score rate (win=1, draw=0.5)")
    axes[1].legend(frameon=False, loc="best")
    fig.tight_layout()
    fig.savefig(out / "mcts_optimization.png", dpi=180)
    fig.savefig(out / "mcts_optimization.pdf")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--pairs", type=int, default=60)
    parser.add_argument("--seed", type=int, default=122200000)
    parser.add_argument("--budgets", type=int, nargs="+", default=list(DEFAULT_BUDGETS))
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--horizon", type=int, default=128)
    parser.add_argument("--variants", nargs="+", choices=tuple(FOCUSED_VARIANTS),
                        default=list(VARIANTS))
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if min(args.pairs, args.seed, args.workers, args.horizon, *args.budgets) <= 0:
        parser.error("pairs, seed, workers, horizon, and budgets must be positive")
    if len(set(args.budgets)) != len(args.budgets):
        parser.error("budgets must be unique")

    if len(set(args.variants)) != len(args.variants):
        parser.error("variants must be unique")
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    with (out / ".run.lock").open("a+b") as lock:
        lock.seek(0)
        if os.name == "nt":
            import msvcrt
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args, out)


def run(args, out):
    root = Path(__file__).resolve().parents[2]
    plan = groups(args.budgets, args.variants, args.horizon)
    config = {
        "ruleset": "v0.3",
        "pairs": args.pairs,
        "seed": args.seed,
        "budgets": args.budgets,
        "workers": args.workers,
        "variants": {name: FOCUSED_VARIANTS[name] for name in args.variants},
        "opponents": list(OPPONENTS),
        "horizon": args.horizon,
        "probability_opponent": "selected v0.3 structure_111, 32 posterior physical samples",
        "selection": "predeclared; no tuning on completed games",
        "source_sha256": source_hashes(root),
    }
    manifest = out / "manifest.json"
    if manifest.exists():
        if not args.resume:
            raise ValueError("Existing study requires --resume")
        if json.loads(manifest.read_text(encoding="utf-8")) != config:
            raise ValueError("Existing output manifest differs from this study")
    elif args.resume:
        raise ValueError("--resume requires an existing matching manifest")
    else:
        if any(path.name != ".run.lock" for path in out.iterdir()):
            raise ValueError("Output directory is nonempty")
        atomic_json(manifest, config)

    out.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    records = []
    jobs = []
    for group in plan:
        for offset in range(args.pairs):
            seed = args.seed + offset
            path = out / "pairs" / group["id"] / f"{seed}.json"
            if path.exists():
                value = json.loads(path.read_text(encoding="utf-8"))
                try:
                    audit_pair(value, group, seed)
                except ValueError as exc:
                    raise ValueError(f"Invalid checkpoint {path}: {exc}") from exc
                records.append(value)
            else:
                jobs.append((group, seed))

    def checkpoint(status):
        summary = summarize(records, plan, status == "complete")
        atomic_json(out / "summary.json", summary)
        write_report(out, summary)
        atomic_json(out / "status.json", {
            "status": status,
            "stage": "mcts_factorial",
            "completed_pairs": len(records),
            "target_pairs": len(plan) * args.pairs,
            "completed_games": len(records) * 2,
            "target_games": len(plan) * args.pairs * 2,
            "elapsed_seconds": time.perf_counter() - started,
            "active_workers": args.workers,
        })

    checkpoint("running")
    try:
        random.Random(args.seed ^ 0x4D435453).shuffle(jobs)
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            futures = {pool.submit(play_pair, job): job for job in jobs}
            for future in as_completed(futures):
                group, seed = futures[future]
                value = future.result()
                audit_pair(value, group, seed)
                atomic_json(out / "pairs" / group["id"] / f"{seed}.json", value)
                records.append(value)
                if len(records) % 3 == 0 or len(records) == len(plan) * args.pairs:
                    checkpoint("running")
                    print(
                        f"completed={len(records) * 2}/{len(plan) * args.pairs * 2}",
                        flush=True,
                    )
        expected = {(group["id"], args.seed + i) for group in plan for i in range(args.pairs)}
        observed = {(item["group"], item["seed"]) for item in records}
        if observed != expected:
            raise AssertionError("incomplete or duplicate pair coverage")
        if source_hashes(root) != config["source_sha256"]:
            raise AssertionError("source files changed during the study")
        atomic_json(out / "audit.json", {
            "passed": True,
            "ruleset": "v0.3",
            "complete_pairs": len(records),
            "complete_games": 2 * len(records),
            "private_observation_boundary": True,
            "card_conservation_checked": True,
            "exact_budget_checked": True,
            "source_hashes_rechecked": True,
            "selection_on_test": False,
        })
        checkpoint("complete")
    except BaseException as exc:
        atomic_json(out / "status.json", {
            "status": "failed",
            "completed_pairs": len(records),
            "error": repr(exc),
        })
        raise


if __name__ == "__main__":
    main()
