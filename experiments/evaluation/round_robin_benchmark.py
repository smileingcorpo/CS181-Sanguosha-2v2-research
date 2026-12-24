"""Long-run paired round-robin benchmark for the simplified 2v2 agents.

Each matchup uses identical game seeds with team assignment swapped, reducing
seat/deal variance. Results are for this engine/rule version only.
"""
from __future__ import annotations
import argparse
import json
import random
import time
from collections import Counter
from dataclasses import asdict
from pathlib import Path

from experiments.evaluation.agent_benchmark import OPPONENT_PROFILES
from sgs2v2.agents.probability.agent import AgentParams, HeuristicAgent
from sgs2v2.engine import Game


POLICIES = ("random", "weak", "balanced", "aggressive", "defensive", "calibrated")


def play(seed: int, policy_a: str, a_team: int, policy_b: str,
         calibrator: dict | None) -> tuple[float, int, int]:
    game = Game(seed)
    agents = {}
    for team, name in ((a_team, policy_a), (1 - a_team, policy_b)):
        if name == "random":
            agents[team] = None
        else:
            params = AgentParams() if name in ("balanced", "calibrated") else OPPONENT_PROFILES[name]
            agents[team] = HeuristicAgent(params, calibrator if name == "calibrated" else None)
    decisions = 0
    while not game.terminal:
        seat = game.current
        team = game.players[seat]["team"]
        agent = agents[team]
        if agent is None:
            action = game.policy_rng.choice(game.legal_actions())
        else:
            action = agent.choose_action(game.observe(seat))
        game.step(action)
        decisions += 1
        if decisions > 10000:
            raise RuntimeError(f"decision cap exceeded (seed={seed})")
    score = 0.5 if game.winner is None else float(game.winner == a_team)
    return score, game.turn_count, decisions


def bootstrap_ci(blocks: list[float], seed: int, samples: int = 5000) -> list[float]:
    rng = random.Random(seed)
    n = len(blocks)
    estimates = sorted(sum(rng.choice(blocks) for _ in range(n)) / n for _ in range(samples))
    return [estimates[int(.025 * samples)], estimates[min(samples - 1, int(.975 * samples))]]


def matchup(a: str, b: str, games_per_side: int, seed_start: int,
            calibrator: dict | None) -> dict:
    blocks, turns, decisions = [], [], []
    wins = draws = losses = 0
    start = time.perf_counter()
    for i in range(games_per_side):
        seed = seed_start + i
        # Same deal seed, opposite team assignment. This is the pairing unit.
        s0, t0, d0 = play(seed, a, 0, b, calibrator)
        s1, t1, d1 = play(seed, a, 1, b, calibrator)
        blocks.append((s0 + s1) / 2)
        turns.extend((t0, t1))
        decisions.extend((d0, d1))
        wins += int(s0 == 1) + int(s1 == 1)
        draws += int(s0 == .5) + int(s1 == .5)
        losses += int(s0 == 0) + int(s1 == 0)
        if (i + 1) % max(1, games_per_side // 20) == 0:
            print(f"  {a} vs {b}: {i+1}/{games_per_side} seed-pairs", flush=True)
    return {
        "agent_a": a, "agent_b": b,
        "seed_pairs": games_per_side, "games": games_per_side * 2,
        "seed_start": seed_start,
        "a_score_rate": sum(blocks) / games_per_side,
        "a_seed_paired_bootstrap_95_ci": bootstrap_ci(blocks, seed_start ^ 0xB007),
        "a_wins": wins, "draws": draws, "a_losses": losses,
        "average_turns": sum(turns) / len(turns),
        "average_decisions": sum(decisions) / len(decisions),
        "elapsed_seconds": round(time.perf_counter() - start, 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--games-per-side", type=int, default=1200,
                        help="seed pairs per matchup; each pair plays both seat assignments")
    parser.add_argument("--seed", type=int, default=320000)
    parser.add_argument("--policies", nargs="+", choices=POLICIES, default=list(POLICIES))
    parser.add_argument("--calibrator", type=Path,
                        default=Path("generated_data/probability_calibrator_agent_policy.json"))
    parser.add_argument("--out", type=Path,
                        default=Path("generated_data/round_robin_longrun.json"))
    args = parser.parse_args()
    if args.games_per_side < 1 or len(args.policies) < 2:
        parser.error("need at least two policies and one or more seed pairs")
    calibrator = json.loads(args.calibrator.read_text(encoding="utf-8")) if "calibrated" in args.policies else None
    report = {
        "benchmark": "paired_round_robin",
        "warning": "Results apply only to the current simplified 2v2 engine and policy implementations.",
        "games_per_side": args.games_per_side,
        "games_per_matchup": args.games_per_side * 2,
        "seed_start": args.seed,
        "policies": args.policies,
        "calibrator": str(args.calibrator) if calibrator is not None else None,
        "matchups": [],
        "completed": False,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    pairs = [(args.policies[i], args.policies[j])
             for i in range(len(args.policies)) for j in range(i + 1, len(args.policies))]
    run_start = time.perf_counter()
    for ix, (a, b) in enumerate(pairs, 1):
        print(f"[{ix}/{len(pairs)}] {a} vs {b}", flush=True)
        result = matchup(a, b, args.games_per_side, args.seed, calibrator)
        report["matchups"].append(result)
        report["elapsed_seconds"] = round(time.perf_counter() - run_start, 2)
        # Checkpoint after every matchup so a long run remains useful if interrupted.
        args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"  score={result['a_score_rate']:.3f} CI={result['a_seed_paired_bootstrap_95_ci']} "
              f"games={result['games']} elapsed={result['elapsed_seconds']}s", flush=True)
    report["completed"] = True
    report["elapsed_seconds"] = round(time.perf_counter() - run_start, 2)
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {args.out} ({report['elapsed_seconds']}s)", flush=True)


if __name__ == "__main__":
    main()

