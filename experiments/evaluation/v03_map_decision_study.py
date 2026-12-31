"""Paired pilot for MAP-completed heuristic and minimax decision methods.

This is an exploratory study of one exact joint-MAP hand allocation under the
exchangeable unseen-card prior. It does not use the real hidden hands.
"""
from __future__ import annotations
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import time

from experiments.evaluation.matched_runner import atomic_json
from sgs2v2.engine import Game
from sgs2v2.agents.baselines.fixed import FixedRuleAgent
from sgs2v2.agents.search.agent import MAPFixedRuleAgent, MAPMinimaxAgent, MAPRuleAgent


def make_agent(name: str, seed: int):
    if name == "fixed":
        return FixedRuleAgent()
    if name in ("map_rule", "map_heuristic"):
        return MAPRuleAgent()
    if name == "map_fixed_h64":
        return MAPFixedRuleAgent(horizon=64, evaluator="material_judgment")
    if name == "map_minimax_d2":
        return MAPMinimaxAgent(depth=2, seed=seed, evaluator="material_judgment")
    raise ValueError(f"Unknown policy: {name}")


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def play_pair(a: str, b: str, seed: int) -> dict:
    outcomes = []
    elapsed = Counter()
    choices = Counter()
    for a_team in (0, 1):
        game = Game(seed, ruleset="v0.3")
        agents = {seat: make_agent(a if player["team"] == a_team else b,
                                   seed * 1009 + seat * 7919)
                  for seat, player in enumerate(game.players)}
        steps = 0
        while not game.terminal:
            seat = game.current
            obs = game.observe(seat)
            started = time.perf_counter()
            action = agents[seat].choose_action(obs)
            dt = time.perf_counter() - started
            if action not in obs["legal_actions"]:
                raise AssertionError(f"Illegal action {action}")
            name = a if game.players[seat]["team"] == a_team else b
            elapsed[name] += dt
            choices[name] += int(len(obs["legal_actions"]) > 1)
            game.step(action, return_obs=False)
            steps += 1
            if steps > 10000:
                raise RuntimeError("Decision safety cap exceeded")
        result = "draw" if game.winner is None else "win" if game.winner == a_team else "loss"
        if game.card_conservation() != Counter(game.card_counts):
            raise AssertionError("Card conservation failed")
        outcomes.append({"a_team": a_team, "result_for_a": result,
                         "winner": game.winner, "turns": game.turn_count})
    return {"seed": seed, "a": a, "b": b, "outcomes": outcomes,
            "elapsed_seconds": dict(elapsed), "nonforced_decisions": dict(choices)}


# These two launchers used the same make_agent/play_pair implementation.
# Accept only the audited legacy launcher revisions, not arbitrary code drift.
DRIVER = "experiments/evaluation/v03_map_decision_study.py"
LEGACY_DRIVERS = {
    "c667e4a6dbc87bd4af1747bafd85a9e06830727e8483a05b0b2ae5f62fde2d51",
    "bf7a716407862e34c74aff316bd6c6d659be74daf51b3c5ea123fed491597f0f",
}


def verify_resume_config(original, current):
    old_hashes = original["source_sha256"]
    new_hashes = current["source_sha256"]
    if ({k: v for k, v in original.items() if k != "source_sha256"}
            != {k: v for k, v in current.items() if k != "source_sha256"}):
        raise ValueError("Resume configuration does not match original manifest")
    if ({k: v for k, v in old_hashes.items() if k != DRIVER}
            != {k: v for k, v in new_hashes.items() if k != DRIVER}
            or (old_hashes[DRIVER] != new_hashes[DRIVER]
                and old_hashes[DRIVER] not in LEGACY_DRIVERS)):
        raise ValueError("Resume source hashes do not match original manifest")


def load_saved_pairs(folder: Path, a: str, b: str, expected: range) -> dict:
    saved = {}
    for path in sorted(folder.glob("*.json")):
        row = json.loads(path.read_text(encoding="utf-8"))
        seed = row["seed"]
        if (type(seed) is not int or seed not in expected or path.stem != str(seed)
                or seed in saved or (row["a"], row["b"]) != (a, b)):
            raise ValueError(f"Invalid pair metadata: {path}")
        games = row["outcomes"]
        if (len(games) != 2 or any(type(g["a_team"]) is not int for g in games)
                or {g["a_team"] for g in games} != {0, 1}):
            raise ValueError(f"Missing or duplicate sides: {path}")
        for game in games:
            winner = game["winner"]
            if winner is not None and (type(winner) is not int or winner not in (0, 1)):
                raise ValueError(f"Invalid winning team: {path}")
            outcome = "draw" if winner is None else "win" if winner == game["a_team"] else "loss"
            if game["result_for_a"] != outcome:
                raise ValueError(f"Inconsistent outcome: {path}")
        saved[seed] = row
    return saved


def run(out: Path, config: dict, resume: bool = False):
    manifest = out / "manifest.json"
    if resume:
        original = json.loads(manifest.read_text(encoding="utf-8"))
        verify_resume_config(original, config)
    else:
        if manifest.exists():
            raise ValueError("Use --resume to reuse an existing manifest")
        original = config
        atomic_json(manifest, config)
    first = config["seed_start"]
    expected = range(first, first + config["pairs_per_matchup"])
    checkpoints = {}
    for a, b in config["matchups"]:
        folder = out / "pairs" / f"{a}_vs_{b}"
        checkpoints[a, b] = load_saved_pairs(folder, a, b, expected) if resume else {}
    existing = sum(map(len, checkpoints.values()))
    target = len(config["matchups"]) * len(expected)
    if resume:
        atomic_json(out / "resume_manifest.json", {"source_sha256": config["source_sha256"],
            "reused_pairs": existing, "remaining_pairs": target - existing})
    print(f"Reusing {existing}/{target} pairs; {target - existing} to run", flush=True)
    groups = []
    for a, b in config["matchups"]:
        rows = []
        folder = out / "pairs" / f"{a}_vs_{b}"
        folder.mkdir(parents=True, exist_ok=True)
        saved = checkpoints[a, b]
        for seed in expected:
            if seed in saved:
                row = saved[seed]
            else:
                row = play_pair(a, b, seed)
                atomic_json(folder / f"{seed}.json", row)
            rows.append(row)
        wins = sum(x["result_for_a"] == "win" for r in rows for x in r["outcomes"])
        draws = sum(x["result_for_a"] == "draw" for r in rows for x in r["outcomes"])
        games = 2 * len(rows)
        groups.append({"a": a, "b": b, "pairs": len(rows), "games": games,
                       "wins": wins, "draws": draws, "losses": games-wins-draws,
                       "win_rate": wins/games,
                       "score_rate": (wins + 0.5*draws)/games,
                       "rows": rows})
        print(f"{a} vs {b}: {wins}/{draws}/{games-wins-draws} "
              f"win_rate={wins/games:.1%}", flush=True)
    summary = {"status": "complete", "note": "Exploratory comparison under this fixed evaluation protocol.",
               "config": original, "reused_pairs": existing, "matchups": groups}
    atomic_json(out / "audit.json", {"passed": True,
        "complete_pairs": target, "complete_games": 2 * target,
        "swapped_teams": True, "legal_actions_checked": True,
        "card_conservation_checked": True})
    atomic_json(out / "summary.json", summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--pairs", type=int, default=10)
    parser.add_argument("--seed", type=int, default=12250000)
    parser.add_argument("--only-matchup", choices=(
        "map_heuristic_vs_fixed", "map_minimax_d2_vs_fixed",
        "map_fixed_h64_vs_fixed", "map_heuristic_vs_map_minimax_d2",
        "map_fixed_h64_vs_map_minimax_d2", "map_heuristic_vs_map_fixed_h64"))
    parser.add_argument("--resume", action="store_true", help="Validate and reuse saved pairs")
    args = parser.parse_args()
    if args.pairs <= 0 or args.seed < 0:
        parser.error("pairs must be positive and seed nonnegative")
    out = args.out.resolve()
    root = Path(__file__).resolve().parents[2]
    sources = [root / "experiments/evaluation/v03_map_decision_study.py",
               root / "sgs2v2/inference/belief_sampling.py",
               root / "sgs2v2/agents/search/agent.py",
               root / "sgs2v2/agents/probability/agent.py",
               root / "sgs2v2/agents/baselines/fixed.py",
               root / "sgs2v2/engine.py"]
    matchups = [["map_heuristic", "fixed"], ["map_minimax_d2", "fixed"],
                ["map_fixed_h64", "fixed"], ["map_heuristic", "map_minimax_d2"],
                ["map_fixed_h64", "map_minimax_d2"], ["map_heuristic", "map_fixed_h64"]]
    if args.resume and not (out / "manifest.json").is_file():
        parser.error("--resume requires an existing manifest.json")
    if args.only_matchup:
        matchups = [pair for pair in matchups
                    if "_vs_".join(pair) == args.only_matchup]
    elif args.resume:
        saved_matchups = json.loads((out / "manifest.json").read_text(encoding="utf-8"))["matchups"]
        if (not saved_matchups or any(pair not in matchups for pair in saved_matchups)
                or len({tuple(pair) for pair in saved_matchups}) != len(saved_matchups)):
            parser.error("Invalid matchups in existing manifest")
        matchups = saved_matchups
    config = {"ruleset": "v0.3", "pairs_per_matchup": args.pairs,
              "seed_start": args.seed, "matchups": matchups,
              "map_prior": "exchangeable unseen-card allocation conditioned on known ownership and hand sizes",
              "map_decision": "exact joint MAP over card-kind hand counts; deterministic tie break",
              "minimax": {"depth": 2, "evaluator": "material_judgment"},
              "map_fixed_rollout": {"policy": "FixedRuleAgent", "horizon_decisions": 64,
                                     "cutoff_evaluator": "material_judgment"},
              "source_sha256": {str(p.relative_to(root)).replace("\\", "/"): sha(p) for p in sources}}
    if not args.resume and out.exists() and any(out.iterdir()):
        parser.error("Use a new empty output directory or --resume")
    out.mkdir(parents=True, exist_ok=True)
    with (out / ".map_decision.lock").open("a+b") as lock:
        lock.seek(0)
        if os.name == "nt":
            import msvcrt
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(out, config, resume=args.resume)


if __name__ == "__main__":
    main()
