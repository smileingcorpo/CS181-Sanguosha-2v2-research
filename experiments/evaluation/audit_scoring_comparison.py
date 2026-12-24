"""Audit the saved scoring experiment without changing its original records."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path

from experiments.evaluation.ablate_scoring_inference import MATCHUPS, _agent
from sgs2v2.engine import Game
from sgs2v2.agents.probability.agent import AgentParams, HeuristicAgent, observe_beliefs


def validate_report(report: dict) -> dict:
    config = report["config"]
    expected = {(a, b, seed, team) for a, b in MATCHUPS
                for seed in range(config["seed_start"],
                                  config["seed_start"] + config["games_per_side"])
                for team in (0, 1)}
    keys = [(r["a"], r["b"], r["seed"], r["a_team"]) for r in report["games"]]
    if report["status"] != "complete" or len(keys) != len(expected) or set(keys) != expected:
        raise ValueError("Missing, duplicate, unexpected, or incomplete game records")
    for row in report["games"]:
        if row["score"] != {"win": 1.0, "draw": .5, "loss": 0.0}[row["result"]]:
            raise ValueError("Result/score mismatch")
    return {"games": len(keys), "unique_games": len(set(keys)),
            "matchups": len(MATCHUPS), "games_per_matchup": 2 * config["games_per_side"]}


def best(actions, scores):
    return actions[max(range(len(actions)), key=lambda i: (scores[i], -i))]


def replay(row: dict, standard, emphasis) -> dict:
    game = Game(row["seed"])
    agents = {seat: _agent(row["a"] if p["team"] == row["a_team"] else row["b"])
              for seat, p in enumerate(game.players)}
    trace = hashlib.sha256()
    counts = Counter()
    examples = []
    while not game.terminal:
        seat = game.current
        obs = game.observe(seat)
        agent = agents[seat]
        action = agent.choose_action(obs)
        counts["decisions"] += 1
        if agent.inference_mode == "history_plus_state":
            counts["history_mode_decisions"] += 1
            eligible = [a for a in obs["legal_actions"]
                        if a["type"] in ("use_dismantle", "use_steal")
                        and a["choice"] == "random_hand"]
            if eligible:
                counts["history_decisions_with_eligible_action"] += 1
                beliefs = observe_beliefs(obs, mode="history_plus_state")
                actions = obs["legal_actions"]
                s0 = [standard.score_action(obs, a, beliefs) for a in actions]
                s3 = [emphasis.score_action(obs, a, beliefs) for a in actions]
                if any(y - x > 1e-12 for x, y in zip(s0, s3)):
                    counts["history_decisions_with_positive_bonus"] += 1
                a0, a3 = best(actions, s0), best(actions, s3)
                if a0 != a3:
                    counts["history_decisions_with_changed_action"] += 1
                    if len(examples) < 2:
                        examples.append({"seed": row["seed"], "a_team": row["a_team"],
                                         "seat": seat, "decision": counts["decisions"],
                                         "standard_action": a0, "emphasis_action": a3})
        if action not in obs["legal_actions"]:
            raise AssertionError("Illegal replay action")
        trace.update(json.dumps([seat, obs["phase"], action], sort_keys=True).encode())
        game.step(action)
        if counts["decisions"] > 10000:
            raise RuntimeError("Decision cap exceeded")
    result = "draw" if game.winner is None else "win" if game.winner == row["a_team"] else "loss"
    if (result, game.turn_count, counts["decisions"]) != (row["result"], row["turns"], row["decisions"]):
        raise AssertionError(f"Replay mismatch: {row}")
    return {"a": row["a"], "b": row["b"], "seed": row["seed"],
            "a_team": row["a_team"], "result": result,
            "trace_sha256": trace.hexdigest(), "counts": dict(counts), "examples": examples}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("audit output already exists; choose a new output path")
    report = json.loads(args.source.read_text(encoding="utf-8"))
    validation = validate_report(report)
    root = Path(__file__).resolve().parents[2]
    missing = [p for p in report["source_sha256"] if not (root / p).is_file()]
    if missing:
        raise ValueError("Saved source paths are unavailable; run this audit from the "
                         "experiment's frozen source snapshot or original Git revision: "
                         + ", ".join(missing))
    hashes_match = {p: hashlib.sha256((root / p).read_bytes()).hexdigest() == digest
                    for p, digest in report["source_sha256"].items()}
    if not all(hashes_match.values()):
        raise ValueError("Original source hashes changed; replay is not an audit of the saved version")
    standard = HeuristicAgent(AgentParams(threat_target_bonus=0))
    emphasis = HeuristicAgent(AgentParams(threat_target_bonus=3))
    rows = []
    for i, row in enumerate(report["games"], 1):
        rows.append(replay(row, standard, emphasis))
        if i % 100 == 0:
            print(f"Replayed and verified {i}/{len(report['games'])} games", flush=True)
    groups = defaultdict(Counter)
    for row in rows:
        groups[f"{row['a']}_vs_{row['b']}"].update(row["counts"])
    indexed = {(r["a"], r["b"], r["seed"], r["a_team"]): r for r in rows}
    comparisons = []
    for a, b in MATCHUPS[:3]:
        paired = [(r, indexed[(a.replace("_standard", "_threat_emphasis"),
                                b.replace("_standard", "_threat_emphasis"),
                                r["seed"], r["a_team"])])
                  for r in rows if r["a"] == a and r["b"] == b]
        comparisons.append({"a": a, "b": b, "games": len(paired),
                            "changed_action_traces": sum(x["trace_sha256"] != y["trace_sha256"] for x, y in paired),
                            "changed_results": sum(x["result"] != y["result"] for x, y in paired)})
    audit = {"status": "complete", "source": str(args.source),
             "source_report_sha256": hashlib.sha256(args.source.read_bytes()).hexdigest(),
             "validation": validation, "source_hashes_match": hashes_match,
             "all_replays_match_saved_results_turns_decisions": True,
             "by_matchup": dict(groups), "standard_vs_emphasis_trace_comparisons": comparisons,
             "games": rows}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in audit.items() if k != "games"}, indent=2), flush=True)


if __name__ == "__main__":
    main()
