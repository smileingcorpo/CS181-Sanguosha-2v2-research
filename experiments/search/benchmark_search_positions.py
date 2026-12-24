"""Measure all search profiles on exactly the same legal observations."""
from dataclasses import asdict
import argparse
import json
from pathlib import Path

from experiments.search.benchmark_search_depth import SOURCE_PATHS, atomic_json, make_profiles
from sgs2v2.agents.search.agent import BeliefSearchAgent
from sgs2v2.engine import Game
from sgs2v2.agents.probability.agent import HeuristicAgent


def main():
    import hashlib
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=945000)
    parser.add_argument("--games", type=int, default=4)
    parser.add_argument("--samples", type=int, default=8)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("output exists")
    bot = HeuristicAgent()
    snapshots = []
    for offset in range(args.games):
        game = Game(args.seed + offset)
        decision = 0
        while not game.terminal and decision <= 40:
            obs = game.observe(game.current)
            if decision in (0, 10, 20, 30, 40) and len(obs["legal_actions"]) > 1:
                snapshots.append({"source_seed": args.seed+offset,
                                  "source_decision": decision, "observation": obs})
            game.step(bot.choose_action(obs))
            decision += 1
    root = Path(__file__).resolve().parents[2]
    report = {"status": "running", "samples": args.samples,
              "source_sha256": {p: hashlib.sha256((root/p).read_bytes()).hexdigest() for p in SOURCE_PATHS},
              "snapshots": snapshots, "rows": []}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    atomic_json(args.out, report)
    for i, snapshot in enumerate(snapshots):
        obs = snapshot["observation"]
        for profile in make_profiles([1,2,3,4,5], 3, ["hp_only", "material", "tactical"])[1:]:
            agent = BeliefSearchAgent(depth=profile["depth"], evaluator=profile["evaluator"],
                                     samples=args.samples, seed=args.seed * 1009 + i)
            action = agent.choose_action(obs)
            report["rows"].append({"snapshot": i, "profile": profile["id"],
                "action": action, "heuristic_action": bot.choose_action(obs),
                "stats": asdict(agent.last_stats), "scores": agent.last_scores})
            atomic_json(args.out, report)
        print(f"Common-observation benchmark {i+1}/{len(snapshots)}", flush=True)
    report["status"] = "complete"
    atomic_json(args.out, report)


if __name__ == "__main__":
    main()
