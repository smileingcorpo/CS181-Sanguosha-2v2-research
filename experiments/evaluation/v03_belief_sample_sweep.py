"""Paired seat-swapped sample-count sensitivity study for v0.3 belief+fixed AI."""
from __future__ import annotations
import argparse
import json
import random
from pathlib import Path
import time
from sgs2v2.engine import Game
from sgs2v2.agents.baselines.fixed import FixedRuleAgent
from sgs2v2.agents.probability.belief_fixed import BeliefGuidedFixedRuleAgent
from experiments.evaluation.benchmark_belief_rollout import summarize


def atomic_json(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")
    tmp.replace(path)


def game(sample_count: int, seed: int, candidate_team: int):
    started = time.perf_counter()
    candidate_seconds = 0.0
    candidate_decisions = 0
    env = Game(seed, ruleset="v0.3")
    agents = {}
    for seat, player in enumerate(env.players):
        if player["team"] == candidate_team:
            agents[seat] = BeliefGuidedFixedRuleAgent(samples=sample_count,
                                                       seed=seed * 1009 + seat * 7919)
        else:
            agents[seat] = FixedRuleAgent()
    decisions = 0
    while not env.terminal:
        seat = env.current
        obs = env.observe(seat)
        tick = time.perf_counter()
        action = agents[seat].choose_action(obs)
        elapsed = time.perf_counter() - tick
        if env.players[seat]["team"] == candidate_team:
            candidate_seconds += elapsed
            candidate_decisions += 1
        if action not in obs["legal_actions"]:
            raise AssertionError("agent emitted an illegal action")
        env.step(action)
        decisions += 1
        if decisions > 10_000:
            raise RuntimeError("decision cap exceeded")
    result = "draw" if env.winner is None else "win" if env.winner == candidate_team else "loss"
    if sum(env.card_conservation().values()) != 79:
        raise AssertionError("card conservation failed")
    return {"seed": seed, "candidate_team": candidate_team, "result": result,
            "score": {"win": 1.0, "draw": 0.5, "loss": 0.0}[result],
            "turns": env.turn_count, "candidate_decisions": candidate_decisions,
            "candidate_seconds": candidate_seconds,
            "elapsed_seconds": time.perf_counter() - started}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--pairs", type=int, default=100)
    p.add_argument("--seed", type=int, default=88900000)
    p.add_argument("--samples", type=int, nargs="+", default=[8, 24, 64, 128])
    a = p.parse_args()
    if a.pairs < 2 or a.seed < 0 or not a.samples or any(n <= 0 for n in a.samples):
        p.error("Need >=2 pairs, a nonnegative seed, and positive sample counts")
    if len(set(a.samples)) != len(a.samples):
        p.error("sample counts must be unique")
    root = a.out.resolve()
    config = {"ruleset": "v0.3", "comparison": "belief_fixed vs fixed", "pairs": a.pairs,
              "seed_start": a.seed, "sample_counts": a.samples,
              "paired_seed_and_seat_swap": True, "draw_score": 0.5}
    manifest = root / "manifest.json"
    if manifest.exists():
        if json.loads(manifest.read_text(encoding="utf-8")) != config:
            raise ValueError("output manifest mismatch")
    elif root.exists() and any(root.iterdir()):
        raise ValueError("nonempty output without manifest")
    else:
        atomic_json(manifest, config)
    started = time.perf_counter()
    for n in a.samples:
        folder = root / f"samples_{n}"
        rows = []
        for offset in range(a.pairs):
            seed = a.seed + offset
            path = folder / f"{seed}.json"
            pair = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
            if (pair.get("seed") != seed or pair.get("sample_count") != n
                    or len(pair.get("rows", [])) != 2
                    or any("candidate_decisions" not in row for row in pair.get("rows", []))):
                pair = {"seed": seed, "sample_count": n,
                        "rows": [game(n, seed, team) for team in (0, 1)]}
                atomic_json(path, pair)
            rows.extend(pair["rows"])
            if (offset + 1) % 10 == 0:
                atomic_json(root / "status.json", {"status": "running", "sample_count": n,
                    "completed_pairs_for_current_count": offset + 1, "target_pairs_per_count": a.pairs,
                    "elapsed_seconds": time.perf_counter() - started})
        summary = summarize(rows, a.seed ^ n)
        summary.update({"sample_count": n, "opponent": "fixed", "paired_seed_and_seat_swap": True})
        atomic_json(root / f"summary_samples_{n}.json", summary)
    paired = {}
    by_count = {}
    for n in a.samples:
        by_seed = {}
        for path in sorted((root / f"samples_{n}").glob("*.json")):
            record = json.loads(path.read_text(encoding="utf-8"))
            by_seed[record["seed"]] = sum(row["score"] for row in record["rows"]) / 2.0
        by_count[n] = by_seed
    rng = random.Random(a.seed ^ 0x51A7)
    for i, first in enumerate(a.samples):
        for second in a.samples[i + 1:]:
            common = sorted(set(by_count[first]) & set(by_count[second]))
            deltas = [by_count[second][seed] - by_count[first][seed] for seed in common]
            boots = sorted(sum(rng.choice(deltas) for _ in deltas) / len(deltas) for _ in range(5000))
            paired[f"{first}_to_{second}"] = {
                "seed_pairs": len(deltas), "mean_score_difference": sum(deltas) / len(deltas),
                "bootstrap_95_ci": [boots[124], boots[4874]],
                "second_higher_seed_pairs": sum(x > 0 for x in deltas),
                "equal_seed_pairs": sum(x == 0 for x in deltas),
                "second_lower_seed_pairs": sum(x < 0 for x in deltas)}
    atomic_json(root / "pairwise_sample_comparisons.json", paired)
    atomic_json(root / "status.json", {"status": "complete", "sample_counts": a.samples,
        "pairs_per_count": a.pairs, "elapsed_seconds": time.perf_counter() - started})


if __name__ == "__main__":
    main()
