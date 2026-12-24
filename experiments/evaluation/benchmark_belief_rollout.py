"""Paired-team benchmark for the untrained belief/random-rollout baseline."""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import random
import time

from sgs2v2.agents.rollout.agent import BeliefRolloutAgent
from sgs2v2.engine import Game
from sgs2v2.agents.probability.agent import AgentParams, HeuristicAgent


def play_game(seed: int, candidate_team: int, opponent: str, samples: int) -> dict:
    game = Game(seed)
    # Separate counters/random seeds per player; teammates use the same algorithm.
    agents = {seat: BeliefRolloutAgent(samples=samples, seed=seed * 1009 + seat * 7919)
              for seat in range(4) if game.players[seat]["team"] == candidate_team}
    rival = HeuristicAgent(AgentParams()) if opponent == "balanced" else None
    decisions = 0
    candidate_seconds = 0.0
    actions = Counter()
    started = time.perf_counter()
    while not game.terminal:
        seat = game.current
        if seat in agents:
            tick = time.perf_counter()
            action = agents[seat].choose_action(game)
            candidate_seconds += time.perf_counter() - tick
            actions[action["type"]] += 1
        elif rival is not None:
            action = rival.choose_action(game.observe(seat))
        else:
            action = game.policy_rng.choice(game.legal_actions())
        game.step(action)
        decisions += 1
        if decisions % 50 == 0:
            print(f"  progress opponent={opponent} seed={seed} team={candidate_team} "
                  f"turn={game.turn_count} decisions={decisions} "
                  f"seconds={time.perf_counter() - started:.1f}", flush=True)
        if decisions > 10000:
            raise RuntimeError("real match exceeded decision cap")
    result = "draw" if game.winner is None else "win" if game.winner == candidate_team else "loss"
    return {"seed": seed, "candidate_team": candidate_team, "opponent": opponent,
            "result": result, "score": {"win": 1.0, "draw": 0.5, "loss": 0.0}[result],
            "winner": game.winner, "turns": game.turn_count, "decisions": decisions,
            "candidate_decisions": sum(a.decisions for a in agents.values()),
            "candidate_seconds": candidate_seconds, "candidate_actions": dict(actions),
            "elapsed_seconds": time.perf_counter() - started}


def team_rows_by_seed(rows: list[dict]) -> dict[int, dict[int, dict]]:
    """Reject duplicate (seed, team) results; allow single rows while running."""
    by_seed: dict[int, dict[int, dict]] = {}
    for row in rows:
        team = row.get('candidate_team')
        seed = row.get('seed')
        if type(seed) is not int or type(team) is not int or team not in (0, 1):
            raise ValueError('Invalid game seed or candidate team')
        block = by_seed.setdefault(seed, {})
        if team in block:
            raise ValueError(f'Duplicate candidate team {team} for seed {seed}')
        block[team] = row
    return by_seed


def validate_swapped_rows(rows: list[dict], seed: int) -> None:
    blocks = team_rows_by_seed(rows)
    if set(blocks) != {seed} or set(blocks[seed]) != {0, 1}:
        raise ValueError(f'Expected one result per candidate team for seed {seed}')


def summarize(rows: list[dict], seed: int) -> dict:
    counts = Counter(row["result"] for row in rows)
    n = len(rows)
    by_seed = team_rows_by_seed(rows)
    # Resample complete seed pairs; the two team assignments are not independent.
    blocks = [list(pair.values()) for pair in by_seed.values() if set(pair) == {0, 1}]
    intervals = None
    if len(blocks) >= 2 and len(blocks) * 2 == n:
        rng = random.Random(seed ^ 0xB007)
        wins, scores = [], []
        for _ in range(3000):
            picked = [row for _ in blocks for row in rng.choice(blocks)]
            wins.append(sum(r["result"] == "win" for r in picked) / n)
            scores.append(sum(r["score"] for r in picked) / n)
        wins.sort()
        scores.sort()
        intervals = {"win_rate": [wins[75], wins[2924]], "score_rate": [scores[75], scores[2924]]}
    candidate_decisions = sum(r["candidate_decisions"] for r in rows)
    candidate_seconds = sum(r["candidate_seconds"] for r in rows)
    return {"games": n, "wins": counts["win"], "draws": counts["draw"], "losses": counts["loss"],
            "win_rate": counts["win"] / n, "score_rate": sum(r["score"] for r in rows) / n,
            "complete_seed_pairs": len(blocks), "paired_bootstrap_95_ci": intervals,
            "by_team": {str(team): {"games": len(part),
                "wins": sum(r["result"] == "win" for r in part),
                "draws": sum(r["result"] == "draw" for r in part),
                "losses": sum(r["result"] == "loss" for r in part)}
                for team in (0, 1) if (part := [r for r in rows if r["candidate_team"] == team])},
            "average_turns": sum(r["turns"] for r in rows) / n,
            "elapsed_seconds": sum(r["elapsed_seconds"] for r in rows),
            "candidate_decisions": candidate_decisions,
            "seconds_per_candidate_decision": candidate_seconds / max(1, candidate_decisions)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=int, default=4)
    parser.add_argument("--games-per-side", type=int, default=50, help="seed pairs per opponent (default: 100 matches per opponent)")
    parser.add_argument("--seed", type=int, default=860000)
    parser.add_argument("--opponents", nargs="+", choices=("random", "balanced"), default=["random", "balanced"])
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.samples <= 0 or args.games_per_side <= 0:
        parser.error("samples and games-per-side must be positive")
    if args.out.exists():
        parser.error("output already exists; choose a new path")
    root = Path(__file__).resolve().parents[2]
    paths = ["sgs2v2/engine.py", "sgs2v2/agents/rollout/agent.py", "sgs2v2/inference/belief_sampling.py",
             "sgs2v2/inference/private_card_knowledge.py", "sgs2v2/agents/probability/agent.py", "sgs2v2/inference/probability_inference.py",
             "experiments/evaluation/benchmark_belief_rollout.py"]
    report = {"status": "running", "config": {"samples": args.samples, "seed_start": args.seed,
        "games_per_side": args.games_per_side, "opponents": args.opponents,
        "candidate": "BeliefRolloutAgent", "continuation": "uniform_random_all_seats_to_terminal",
        "outcome_scores": {"win": 1, "draw": 0.5, "loss": 0},
        "opponent_balanced_parameters": asdict(AgentParams()), "calibrator": None,
        "team0_seats_zero_based": [0, 3], "team1_seats_zero_based": [1, 2]},
        "source_sha256": {p: hashlib.sha256((root / p).read_bytes()).hexdigest() for p in paths},
        "games": [], "summaries": {}}
    args.out.parent.mkdir(parents=True, exist_ok=True)

    def save():
        for opponent in args.opponents:
            rows = [r for r in report["games"] if r["opponent"] == opponent]
            if rows:
                report["summaries"][opponent] = summarize(rows, args.seed)
        temporary = args.out.with_suffix(args.out.suffix + ".tmp")
        temporary.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        temporary.replace(args.out)

    save()
    try:
        for opponent in args.opponents:
            for offset in range(args.games_per_side):
                for team in (0, 1):
                    row = play_game(args.seed + offset, team, opponent, args.samples)
                    report["games"].append(row)
                    save()
                    print(f"{opponent} pair={offset + 1}/{args.games_per_side} team={team} "
                          f"{row['result']} turns={row['turns']} seconds={row['elapsed_seconds']:.2f}", flush=True)
        report["status"] = "complete"
    except BaseException as exc:
        report["status"] = "interrupted" if isinstance(exc, KeyboardInterrupt) else "failed"
        report["error"] = repr(exc)
        raise
    finally:
        save()
    print(json.dumps(report["summaries"], indent=2), flush=True)


if __name__ == "__main__":
    main()
