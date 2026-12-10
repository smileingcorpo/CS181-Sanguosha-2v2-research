"""Generate decision snapshots for the probability-inference baseline.

The agent-facing JSONL never contains opponents' exact hands. Ground-truth labels
are written to a separate audit JSONL and must not be fed to the policy.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
import math
from pathlib import Path
from typing import Any

from sgs2v2.engine import CARD_COUNTS, Game


BELIEF_TYPES = ("dodge", "peach")


def unseen_counts(game: Game, viewer: int) -> dict[str, int]:
    """Card counts unknown to viewer under v0 baseline (own hand/public cards known)."""
    known = Counter(game.players[viewer]["hand"])
    known.update(game.discard_pile)
    known.update(game.resolving)
    for player in game.players:
        known.update(card for card in player["equipment"].values() if card)
    remaining = {card: CARD_COUNTS[card] - known[card] for card in CARD_COUNTS}
    if any(count < 0 for count in remaining.values()):
        raise ValueError(f"Known-card accounting exceeded deck composition: {remaining}")
    return remaining


def probability_at_least_one(unseen_total: int, count: int, hand_size: int) -> float:
    if hand_size <= 0 or count <= 0 or unseen_total <= 0:
        return 0.0
    if hand_size > unseen_total:
        raise ValueError("Hand size exceeds number of unknown cards")
    no_card = math.comb(unseen_total - count, hand_size) / math.comb(unseen_total, hand_size)
    return 1.0 - no_card


def make_records(game: Game, episode_id: int, decision_index: int, include_log: bool = False) -> tuple[dict[str, Any], dict[str, Any]]:
    viewer = game.current
    obs = game.observe(viewer)
    if not include_log:
        obs["visible_log_event_count"] = len(obs.pop("log"))
    unknown = unseen_counts(game, viewer)
    unknown_total = sum(unknown.values())
    opponents = []
    truth = []
    for player in game.players:
        seat = player["seat"]
        if not player["alive"] or player["team"] == game.players[viewer]["team"]:
            continue
        hand_size = len(player["hand"])
        beliefs = {
            kind: probability_at_least_one(unknown_total, unknown[kind], hand_size)
            for kind in BELIEF_TYPES
        }
        opponents.append({"seat": seat, "hand_size": hand_size, "belief": beliefs})
        truth.append({
            "seat": seat,
            "hand": dict(Counter(player["hand"])),
            "has_dodge": "dodge" in player["hand"],
            "has_peach": "peach" in player["hand"],
        })

    sample_id = f"{episode_id}:{decision_index}"
    policy_record = {
        "schema_version": 2,
        "sample_id": sample_id,
        "episode_id": episode_id,
        "decision_index": decision_index,
        "viewer": viewer,
        "team": game.players[viewer]["team"],
        "observation": obs,
        "unseen_card_counts": unknown,
        "unseen_total": unknown_total,
        "opponent_beliefs": opponents,
        "behavior_policy": "uniform_random_legal_action_v0",
        "chosen_action": None,
        "terminal_reward": None,
    }
    audit_record = {
        "schema_version": 2,
        "sample_id": sample_id,
        "hidden_opponent_hands": truth,
        "note": "AUDIT ONLY: never provide this file to an acting policy.",
    }
    return policy_record, audit_record


def generate(games: int, seed: int, policy_path: Path, audit_path: Path, include_log: bool = False) -> dict[str, Any]:
    policy_path.parent.mkdir(parents=True, exist_ok=True)
    audit_path.parent.mkdir(parents=True, exist_ok=True)
    total_decisions = 0
    results = Counter()
    turns = []
    with policy_path.open("w", encoding="utf-8") as pf, audit_path.open("w", encoding="utf-8") as af:
        for game_index in range(games):
            episode_id = game_index
            game = Game(seed=seed + game_index)
            episode_records = []
            decision_index = 0
            while not game.terminal:
                actions = game.legal_actions()
                if not actions:
                    raise RuntimeError(f"No legal action at {game.phase}, seat={game.current}")
                policy_record, audit_record = make_records(game, episode_id, decision_index, include_log=include_log)
                action = game.policy_rng.choice(actions)
                policy_record["chosen_action"] = action
                episode_records.append((policy_record, audit_record))
                game.step(action)
                decision_index += 1
            reward = 0 if game.winner is None else (1 if game.winner == 0 else -1)
            for policy_record, audit_record in episode_records:
                policy_record["terminal_reward"] = reward if policy_record["team"] == 0 else -reward
                pf.write(json.dumps(policy_record, ensure_ascii=False, separators=(",", ":")) + "\n")
                af.write(json.dumps(audit_record, ensure_ascii=False, separators=(",", ":")) + "\n")
            total_decisions += decision_index
            turns.append(game.turn_count)
            results["draws" if game.winner is None else f"team_{game.winner}_wins"] += 1
    return {
        "games": games,
        "decision_samples": total_decisions,
        "results": dict(results),
        "average_turns": sum(turns) / len(turns) if turns else 0.0,
        "policy_data": str(policy_path),
        "audit_labels": str(audit_path),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--games", type=int, default=10)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--out", type=Path, default=Path("generated_data/probability_policy.jsonl"))
    parser.add_argument("--audit-out", type=Path, default=Path("generated_data/probability_audit.jsonl"))
    parser.add_argument("--include-log", action="store_true", help="Store the full visible event history in every snapshot (large output).")
    args = parser.parse_args()
    print(json.dumps(generate(args.games, args.seed, args.out, args.audit_out, include_log=args.include_log), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()


