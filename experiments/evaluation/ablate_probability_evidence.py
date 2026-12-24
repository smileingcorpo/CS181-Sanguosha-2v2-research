"""Compare deck prior, current public-state evidence, and history-conditioned beliefs."""
from __future__ import annotations
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random
import time

from sgs2v2.engine import Game
from sgs2v2.agents.probability.agent import AgentParams, HeuristicAgent

MODES = ("deck_prior", "state_only", "history_plus_state")
MODE_LABELS = {
    "deck_prior": "Deck composition + hand size only",
    "state_only": "Current visible card depletion + hand size",
    "history_plus_state": "Current state + exact seat-specific historical card evidence",
}
MATCHUPS = [("deck_prior", "state_only"), ("deck_prior", "history_plus_state"),
            ("state_only", "history_plus_state"),
            *((mode, "random") for mode in MODES)]


def play(seed: int, a_mode: str, b_mode: str, a_team: int) -> dict:
    game = Game(seed)
    agents = {}
    for seat in range(4):
        team = game.players[seat]["team"]
        if team == a_team:
            agents[seat] = HeuristicAgent(AgentParams(), inference_mode=a_mode)
        elif b_mode != "random":
            agents[seat] = HeuristicAgent(AgentParams(), inference_mode=b_mode)
    started = time.perf_counter()
    decisions = 0
    while not game.terminal:
        seat = game.current
        if seat in agents:
            action = agents[seat].choose_action(game.observe(seat))
        else:
            action = game.policy_rng.choice(game.legal_actions())
        if action not in game.legal_actions():
            raise AssertionError(f"illegal action: {action}")
        game.step(action)
        decisions += 1
        if decisions > 10000:
            raise RuntimeError("decision cap exceeded")
    result = "draw" if game.winner is None else "win" if game.winner == a_team else "loss"
    return {"seed": seed, "a_mode": a_mode, "b_mode": b_mode, "a_team": a_team,
            "result": result, "score": {"win": 1.0, "draw": .5, "loss": 0.0}[result],
            "turns": game.turn_count, "decisions": decisions,
            "elapsed_seconds": time.perf_counter() - started}


def summarize(rows: list[dict], a_mode: str, b_mode: str, seed: int) -> dict:
    n = len(rows)
    counts = Counter(r["result"] for r in rows)
    by_seed = {}
    for row in rows:
        by_seed.setdefault(row["seed"], []).append(row)
    blocks = [v for v in by_seed.values() if len(v) == 2]
    ci = None
    if blocks and len(blocks) * 2 == n:
        rng = random.Random(seed ^ sum(map(ord, a_mode + b_mode)))
        draws = []
        for _ in range(3000):
            selected = [rng.choice(blocks) for _ in blocks]
            draws.append(sum(r["score"] for block in selected for r in block) / n)
        draws.sort()
        ci = [draws[75], draws[2924]]
    return {"a_mode": a_mode, "b_mode": b_mode, "games": n,
            "wins": counts["win"], "draws": counts["draw"], "losses": counts["loss"],
            "a_score_rate": sum(r["score"] for r in rows) / n,
            "a_win_rate": counts["win"] / n, "paired_seed_score_95_ci": ci,
            "mean_turns": sum(r["turns"] for r in rows) / n,
            "elapsed_seconds": sum(r["elapsed_seconds"] for r in rows)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--games-per-side", type=int, default=50,
                        help="seed pairs per matchup; default is 100 matches")
    parser.add_argument("--seed", type=int, default=920000)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.games_per_side <= 0:
        parser.error("games-per-side must be positive")
    root = Path(__file__).resolve().parents[2]
    tracked = ["sgs2v2/engine.py", "sgs2v2/agents/probability/agent.py",
               "sgs2v2/inference/probability_inference.py", "sgs2v2/inference/private_card_knowledge.py",
               "experiments/evaluation/ablate_probability_evidence.py"]
    config = {"games_per_side_per_matchup": args.games_per_side,
              "games_per_matchup": args.games_per_side * 2, "seed_start": args.seed,
              "score_params": "AgentParams defaults, identical across all inference modes",
              "modes": {mode: MODE_LABELS[mode] for mode in MODES},
              "matchups": MATCHUPS, "calibrator": None,
              "score": {"win": 1, "draw": .5, "loss": 0},
              "interpretation": "deck_prior is a static base prior; state_only conditions on current visible card depletion; history_plus_state additionally conditions on guaranteed seat-specific cards retained from visible history"}
    report = {"status": "running", "config": config,
              "source_sha256": {p: hashlib.sha256((root / p).read_bytes()).hexdigest() for p in tracked},
              "games": [], "matchups": {}, "execution_segments": []}
    if args.out.exists():
        if not args.resume:
            parser.error("output exists; pass --resume to continue matching experiment")
        existing = json.loads(args.out.read_text(encoding="utf-8"))
        if existing.get("config") != config:
            parser.error("existing output configuration does not match")
        report = existing
        report.setdefault("execution_segments", []).append({"resumed": True,
            "script_sha256": report["source_sha256"]["experiments/evaluation/ablate_probability_evidence.py"]})
    else:
        report["execution_segments"].append({"resumed": False,
            "script_sha256": report["source_sha256"]["experiments/evaluation/ablate_probability_evidence.py"]})
    args.out.parent.mkdir(parents=True, exist_ok=True)

    def save():
        for a, b in MATCHUPS:
            rows = [r for r in report["games"] if r["a_mode"] == a and r["b_mode"] == b]
            if rows:
                report["matchups"][f"{a}_vs_{b}"] = summarize(rows, a, b, args.seed)
        args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    save()
    try:
        for idx, (a, b) in enumerate(MATCHUPS, 1):
            done = {(r["seed"], r["a_team"]) for r in report["games"]
                    if r["a_mode"] == a and r["b_mode"] == b}
            for i in range(args.games_per_side):
                for team in (0, 1):
                    if (args.seed + i, team) in done:
                        continue
                    row = play(args.seed + i, a, b, team)
                    report["games"].append(row)
                    save()
                    if (i + 1) % 10 == 0 or i == 0:
                        print(f"matchup {idx}/{len(MATCHUPS)} {a} vs {b}: "
                              f"pair {i+1}/{args.games_per_side}, team={team}, {row['result']}", flush=True)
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
