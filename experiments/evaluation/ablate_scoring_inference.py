"""Test whether a stronger hand-threat scoring term reveals value in richer beliefs."""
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

MODES = ("deck_prior", "state_only", "history_plus_state")
SCORING = {"standard": 0.0, "threat_emphasis": 3.0}
POLICIES = {f"{mode}_{score}": (mode, bonus)
            for score, bonus in SCORING.items() for mode in MODES}
MATCHUPS = [
    ("deck_prior_standard", "state_only_standard"),
    ("deck_prior_standard", "history_plus_state_standard"),
    ("state_only_standard", "history_plus_state_standard"),
    ("deck_prior_threat_emphasis", "state_only_threat_emphasis"),
    ("deck_prior_threat_emphasis", "history_plus_state_threat_emphasis"),
    ("state_only_threat_emphasis", "history_plus_state_threat_emphasis"),
    ("deck_prior_standard", "deck_prior_threat_emphasis"),
    ("state_only_standard", "state_only_threat_emphasis"),
    ("history_plus_state_standard", "history_plus_state_threat_emphasis"),
]


def _agent(policy_id: str) -> HeuristicAgent:
    mode, bonus = POLICIES[policy_id]
    return HeuristicAgent(AgentParams(threat_target_bonus=bonus), inference_mode=mode)


def play(seed: int, a_id: str, b_id: str, a_team: int) -> dict:
    game = Game(seed)
    agents = {}
    for seat in range(4):
        team = game.players[seat]["team"]
        if team == a_team:
            agents[seat] = _agent(a_id)
        elif b_id != "random":
            agents[seat] = _agent(b_id)
    start = time.perf_counter()
    decisions = 0
    while not game.terminal:
        seat = game.current
        action = (agents[seat].choose_action(game.observe(seat)) if seat in agents
                  else game.policy_rng.choice(game.legal_actions()))
        if action not in game.legal_actions():
            raise AssertionError(f"illegal action {action}")
        game.step(action)
        decisions += 1
        if decisions > 10000:
            raise RuntimeError("decision cap exceeded")
    result = "draw" if game.winner is None else "win" if game.winner == a_team else "loss"
    return {"seed": seed, "a": a_id, "b": b_id, "a_team": a_team,
            "result": result, "score": {"win": 1.0, "draw": .5, "loss": 0.0}[result],
            "turns": game.turn_count, "decisions": decisions,
            "elapsed_seconds": time.perf_counter() - start}


def summarize(rows: list[dict], a: str, b: str, seed: int) -> dict:
    n = len(rows)
    counts = Counter(r["result"] for r in rows)
    grouped = {}
    for row in rows:
        grouped.setdefault(row["seed"], []).append(row)
    blocks = [block for block in grouped.values() if len(block) == 2]
    ci = None
    if len(blocks) * 2 == n and blocks:
        rng = random.Random(seed ^ sum(map(ord, a + b)))
        values = []
        for _ in range(3000):
            picked = [rng.choice(blocks) for _ in blocks]
            values.append(sum(row["score"] for block in picked for row in block) / n)
        values.sort()
        ci = [values[75], values[2924]]
    return {"a": a, "b": b, "games": n,
            "wins": counts["win"], "draws": counts["draw"], "losses": counts["loss"],
            "a_score_rate": sum(r["score"] for r in rows) / n,
            "a_win_rate": counts["win"] / n, "paired_seed_score_95_ci": ci,
            "mean_turns": sum(r["turns"] for r in rows) / n,
            "elapsed_seconds": sum(r["elapsed_seconds"] for r in rows)}



def validate_resume(saved: dict, config: dict, source_sha256: dict) -> None:
    """Compare JSON-normalized configuration and refuse mixed source versions."""
    if saved.get("config") != json.loads(json.dumps(config)):
        raise ValueError("output config mismatch")
    if saved.get("source_sha256") != source_sha256:
        raise ValueError("source hashes changed; choose a new output file")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--games-per-side", type=int, default=50,
                        help="seed pairs per matchup; default is 100 games")
    parser.add_argument("--seed", type=int, default=930000)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.games_per_side <= 0:
        parser.error("games-per-side must be positive")
    root = Path(__file__).resolve().parents[2]
    tracked = ["sgs2v2/engine.py", "sgs2v2/agents/probability/agent.py",
               "sgs2v2/inference/probability_inference.py", "sgs2v2/inference/private_card_knowledge.py",
               "experiments/evaluation/ablate_scoring_inference.py"]
    config = {"games_per_side": args.games_per_side,
              "games_per_matchup": 2 * args.games_per_side,
              "seed_start": args.seed, "matchups": MATCHUPS,
              "scoring": {"standard": {"threat_target_bonus": 0.0},
                          "threat_emphasis": {"threat_target_bonus": 3.0}},
              "fixed_params_other_than_threat_target_bonus": asdict(AgentParams()),
              "inference_modes": list(MODES), "calibrator": None,
              "score": {"win": 1, "draw": .5, "loss": 0},
              "threat_bonus_definition": "3.0 * max(0, weighted sum over cards of P(target has card | evidence) - P(target has card | current unseen-pool prior)); uses existing built-in card weights"}
    report = {"status": "running", "config": config,
              "source_sha256": {p: hashlib.sha256((root / p).read_bytes()).hexdigest() for p in tracked},
              "games": [], "matchups": {}, "execution_segments": []}
    if args.out.exists():
        if not args.resume:
            parser.error("output exists; pass --resume for matching experiment")
        old = json.loads(args.out.read_text(encoding="utf-8"))
        try:
            validate_resume(old, config, report["source_sha256"])
        except ValueError as exc:
            parser.error(str(exc))
        report = old
        report.setdefault("execution_segments", []).append({"resumed": True})
    else:
        report["execution_segments"].append({"resumed": False})
    args.out.parent.mkdir(parents=True, exist_ok=True)

    def save():
        for a, b in MATCHUPS:
            rows = [r for r in report["games"] if r["a"] == a and r["b"] == b]
            if rows:
                report["matchups"][f"{a}_vs_{b}"] = summarize(rows, a, b, args.seed)
        args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    save()
    try:
        for idx, (a, b) in enumerate(MATCHUPS, 1):
            done = {(r["seed"], r["a_team"]) for r in report["games"]
                    if r["a"] == a and r["b"] == b}
            for i in range(args.games_per_side):
                for team in (0, 1):
                    if (args.seed + i, team) in done:
                        continue
                    row = play(args.seed + i, a, b, team)
                    report["games"].append(row)
                    save()
                    if i == 0 or (i + 1) % 10 == 0:
                        print(f"matchup {idx}/{len(MATCHUPS)} {a} vs {b} "
                              f"pair {i+1}/{args.games_per_side} team={team}: {row['result']}", flush=True)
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
