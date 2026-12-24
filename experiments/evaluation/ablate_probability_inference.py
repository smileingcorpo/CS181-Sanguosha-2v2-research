"""Paired factorial ablation: scoring profile x hidden-card inference mode."""
from __future__ import annotations
import argparse
from collections import Counter
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import random
import time

from sgs2v2.engine import Game
from sgs2v2.agents.probability.agent import AgentParams, HeuristicAgent


def policies():
    base = asdict(AgentParams())
    fast = {**base, "kill_damage": 2.6, "low_hp_bonus": 3.4,
            "draw_card_value": 1.7, "hand_disruption": 1.1}
    return {f"{score}_{mode}": {"score": score, "inference": mode,
            "params": AgentParams(**params)}
            for score, params in (("default", base), ("mixed_fast", fast))
            for mode in ("prior_only", "full")}


def play(seed: int, a_id: str, b_id: str, a_team: int) -> dict:
    game = Game(seed)
    configs = policies()
    a, b = configs[a_id], configs[b_id]
    agents = {}
    for seat in range(4):
        team = game.players[seat]["team"]
        cfg = a if team == a_team else b
        agents[seat] = HeuristicAgent(cfg["params"], inference_mode=cfg["inference"])
    decisions = 0
    started = time.perf_counter()
    while not game.terminal:
        seat = game.current
        action = agents[seat].choose_action(game.observe(seat))
        if action not in game.legal_actions():
            raise AssertionError(f"illegal action: {action}")
        game.step(action)
        decisions += 1
        if decisions > 10000:
            raise RuntimeError("decision cap exceeded")
    result = "draw" if game.winner is None else "win" if game.winner == a_team else "loss"
    return {"seed": seed, "a": a_id, "b": b_id, "a_team": a_team, "result": result,
            "score": {"win": 1.0, "draw": .5, "loss": 0.0}[result],
            "turns": game.turn_count, "decisions": decisions,
            "elapsed_seconds": time.perf_counter() - started}


def summarize(rows: list[dict], a_id: str, b_id: str, seed: int) -> dict:
    n = len(rows)
    counts = Counter(r["result"] for r in rows)
    by_seed = {}
    for row in rows:
        by_seed.setdefault(row["seed"], []).append(row)
    blocks = [v for v in by_seed.values() if len(v) == 2]
    ci = None
    if blocks and len(blocks) * 2 == n:
        rng = random.Random(seed ^ sum(map(ord, a_id + b_id)))
        vals = []
        for _ in range(3000):
            sample = [rng.choice(blocks) for _ in blocks]
            vals.append(sum(r["score"] for block in sample for r in block) / n)
        vals.sort()
        ci = [vals[75], vals[2924]]
    return {"a": a_id, "b": b_id, "games": n, "wins": counts["win"],
            "draws": counts["draw"], "losses": counts["loss"],
            "a_score_rate": sum(r["score"] for r in rows) / n,
            "a_win_rate": counts["win"] / n, "paired_seed_score_95_ci": ci,
            "mean_turns": sum(r["turns"] for r in rows) / n,
            "elapsed_seconds": sum(r["elapsed_seconds"] for r in rows)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--games-per-side", type=int, default=50, help="seed pairs per matchup; default 100 matches")
    parser.add_argument("--seed", type=int, default=910000)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--resume", action="store_true", help="resume matching incomplete output")
    args = parser.parse_args()
    if args.games_per_side <= 0:
        parser.error("games-per-side must be positive")
    root = Path(__file__).resolve().parents[2]
    tracked = ["sgs2v2/engine.py", "sgs2v2/agents/probability/agent.py", "sgs2v2/inference/probability_inference.py",
               "sgs2v2/inference/private_card_knowledge.py", "experiments/evaluation/ablate_probability_inference.py"]
    cfgs = policies()
    ids = list(cfgs)
    matchups = [(ids[i], ids[j]) for i in range(len(ids)) for j in range(i + 1, len(ids))]
    report = {"status": "running", "method": "paired factorial self-play ablation",
        "config": {"games_per_side_per_matchup": args.games_per_side,
                   "games_per_matchup": 2 * args.games_per_side, "seed_start": args.seed,
                   "policies": {k: {"scoring": v["score"], "inference": v["inference"],
                                    "parameters": asdict(v["params"])} for k, v in cfgs.items()},
                   "prior_only_definition": "fixed full-deck hypergeometric prior by hand size; ignores visible depletion, known-card history, and target-specific evidence; threat bonus disabled; stolen-card value uses full-deck mean",
                   "full_definition": "uncalibrated posterior conditioned on public card depletion and acting player's exact known-card history",
                   "score": {"win": 1, "draw": .5, "loss": 0}},
        "source_sha256": {p: hashlib.sha256((root / p).read_bytes()).hexdigest() for p in tracked},
        "execution_segments": [], "games": [], "matchups": {}}
    current_script_hash = report["source_sha256"]["experiments/evaluation/ablate_probability_inference.py"]
    if args.out.exists():
        if not args.resume:
            parser.error("output exists; pass --resume only to continue the matching experiment")
        existing = json.loads(args.out.read_text(encoding="utf-8"))
        if existing.get("config") != report["config"]:
            parser.error("existing output configuration does not match this run")
        report = existing
        report.setdefault("execution_segments", []).append({"script_sha256": current_script_hash, "resumed": True})
    else:
        report["execution_segments"].append({"script_sha256": current_script_hash, "resumed": False})
    args.out.parent.mkdir(parents=True, exist_ok=True)

    def save():
        for a_id, b_id in matchups:
            rows = [r for r in report["games"] if r["a"] == a_id and r["b"] == b_id]
            if rows:
                report["matchups"][f"{a_id}_vs_{b_id}"] = summarize(rows, a_id, b_id, args.seed)
        args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    save()
    try:
        total = len(matchups)
        for mi, (a_id, b_id) in enumerate(matchups, 1):
            completed = {(r["seed"], r["a_team"]) for r in report["games"]
                         if r["a"] == a_id and r["b"] == b_id}
            for i in range(args.games_per_side):
                for a_team in (0, 1):
                    if (args.seed + i, a_team) in completed:
                        continue
                    row = play(args.seed + i, a_id, b_id, a_team)
                    report["games"].append(row)
                    save()
                    print(f"[{mi}/{total}] {a_id} vs {b_id} seedpair={i+1}/{args.games_per_side} "
                          f"a_team={a_team} {row['result']} turns={row['turns']} "
                          f"{row['elapsed_seconds']:.2f}s", flush=True)
        report["status"] = "complete"
    except BaseException as exc:
        report["status"] = "interrupted" if isinstance(exc, KeyboardInterrupt) else "failed"
        report["error"] = repr(exc)
        raise
    finally:
        save()
    print(json.dumps(report["matchups"], indent=2), flush=True)

if __name__ == "__main__":
    main()
