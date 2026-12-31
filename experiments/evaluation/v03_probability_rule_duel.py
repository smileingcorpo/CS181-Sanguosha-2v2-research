"""One local override of unchanged fixed rules: a late Duel without a Kill.

No rollouts or learned scores. Hidden-hand labels are used after action selection
for evaluation only. Frozen profiles share seed blocks and swap team assignments.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import time

from experiments.evaluation.matched_runner import atomic_json, run_matched
from experiments.evaluation.v03_mcts_optimization import bootstrap, stable_seed
from sgs2v2.agents.baselines.fixed import FixedRuleAgent
from sgs2v2.agents.probability.agent import visible_unseen_counts
from sgs2v2.engine import Game, card_kind_counts
from sgs2v2.inference.private_card_knowledge import (
    condition_hypergeometric_belief,
    known_cards_by_seat,
)
from sgs2v2.inference.probability_inference import probability_at_least_one

PROFILES = ("fixed", "empty", "state", "certain", "history")
THRESHOLD = 0.85


def certified_no_kill(log):
    """A skipped response proves absence until that seat can acquire a card.

    A declined response is not evidence of absence. Treat all acquisitions,
    including publicly signaled hidden steals, as invalidating the proof.
    """
    absent = set()
    for event in log:
        kind = event.get("kind")
        if kind == "no_response_kill":
            absent.add(event["seat"])
        elif kind in ("draw", "grace_pick", "death"):
            absent.discard(event["seat"])
        elif kind in ("steal_attempt", "stolen_equipment", "stolen_hand"):
            absent.discard(event["source"])
    return absent


def duel_options(obs, fixed):
    """Only add a turn-end Duel that FixedRuleAgent refused for lack of Kill."""
    if obs["phase"] != "play" or fixed["type"] != "end_play":
        return []
    if "kill" in obs["players"][obs["viewer"]]["hand"]:
        return []
    return [action for action in obs["legal_actions"] if action["type"] == "use_duel"]


def no_kill_probabilities(obs, options):
    viewer = obs["viewer"]
    sizes = {p["seat"]: p["hand_count"] for p in obs["players"]
             if p["alive"] and p["seat"] != viewer}
    unseen = visible_unseen_counts(obs)
    visible_log = obs.get("log", ())
    known = known_cards_by_seat(visible_log, viewer)
    certified = certified_no_kill(visible_log)
    probabilities = {}
    for action in options:
        seat = action["target"]
        state = 1 - probability_at_least_one(sum(unseen.values()), unseen["kill"], sizes[seat])
        exact = 1 - condition_hypergeometric_belief(unseen, sizes, known, seat, "kill")
        # Positive known ownership takes precedence over a historical exclusion.
        history = 1.0 if seat in certified and not known.get(seat, {}).get("kill") else exact
        probabilities[seat] = {"state": state, "history": history}
    return probabilities


class LateDuelFixedRuleAgent(FixedRuleAgent):
    """The original FixedRule policy plus an optional conservative Duel gate."""
    def __init__(self, profile):
        if profile not in PROFILES:
            raise ValueError(f"Unknown profile: {profile}")
        self.profile = profile
        self.last_override = None

    def choose_action(self, obs):
        fixed = super().choose_action(obs)
        self.last_override = None
        if self.profile == "fixed":
            return fixed
        options = duel_options(obs, fixed)
        if not options:
            return fixed
        if self.profile == "empty":
            values = {a["target"]: float(obs["players"][a["target"]]["hand_count"] == 0)
                      for a in options}
        else:
            mode = "state" if self.profile == "state" else "history"
            values = {seat: p[mode] for seat, p in no_kill_probabilities(obs, options).items()}
        own_hp = obs["players"][obs["viewer"]]["hp"]
        threshold = 1.0 if self.profile in ("empty", "certain") or own_hp <= 1 else THRESHOLD
        feasible = [a for a in options if values[a["target"]] >= threshold]
        if not feasible:
            return fixed
        action = min(feasible, key=lambda a: (-values[a["target"]],
                     obs["players"][a["target"]]["hp"], a["target"]))
        self.last_override = values[action["target"]]
        return action


def play_game(job):
    group, seed, team = job["group"], job["seed"], job["team"]
    game = Game(seed, ruleset="v0.3")
    policies = {p["seat"]: (LateDuelFixedRuleAgent(group) if p["team"] == team else FixedRuleAgent())
                for p in game.players}
    events, calibration = Counter(), defaultdict(Counter)
    decisions, seconds = 0, 0.0
    expected = Counter(game.card_counts)
    for _ in range(10_000):
        if game.terminal:
            break
        seat = game.current
        candidate = game.players[seat]["team"] == team
        obs = game.observe(seat)
        if any(p["hand"] is not None for p in obs["players"] if p["seat"] != seat):
            raise AssertionError("Private observation boundary failed")
        policy = policies[seat]
        start = time.perf_counter()
        action = policy.choose_action(obs)
        if candidate:
            seconds += time.perf_counter() - start
            decisions += 1
            # Truth reads are confined to diagnostics and happen after choosing.
            if policy.last_override is not None:
                target = action["target"]
                no_kill = not card_kind_counts(game.players[target]["hand"])["kill"]
                events["overrides"] += 1
                events["nonempty_overrides"] += int(obs["players"][target]["hand_count"] > 0)
                events["correct_absence"] += int(no_kill)
                events["expected_absence"] += policy.last_override
                if not no_kill and policy.last_override == 1.0:
                    raise AssertionError("Certain Duel gate contradicted by engine")
            if group == "fixed":
                options = duel_options(obs, action)
                if options:
                    events["eligible_nodes"] += 1
                    probabilities = no_kill_probabilities(obs, options)
                    for target, values in probabilities.items():
                        if not obs["players"][target]["hand_count"]:
                            continue  # avoid inflating calibration with trivial empty hands
                        truth = float(not card_kind_counts(game.players[target]["hand"])["kill"])
                        for name, p in values.items():
                            stats = calibration[name]
                            stats["n"] += 1
                            stats["squared_error"] += (p - truth) ** 2
                            stats["above_gate"] += int(p >= THRESHOLD)
                            stats["above_gate_correct"] += int(p >= THRESHOLD and truth == 1)
                            if name == "history" and p == 1.0 and truth != 1:
                                raise AssertionError("Historical absence contradicted by engine")
        if action not in obs["legal_actions"]:
            raise AssertionError("Illegal action")
        game.step(action, return_obs=False)
        if game.card_conservation() != expected:
            raise AssertionError("Card conservation failed")
    if not game.terminal:
        raise RuntimeError("Decision safety cap exceeded")
    result = "draw" if game.winner is None else "win" if game.winner == team else "loss"
    return {"group": group, "seed": seed, "candidate_team": team,
            "result": result, "score": {"win": 1., "draw": .5, "loss": 0.}[result],
            "candidate_seconds": seconds, "candidate_decisions": decisions,
            "events": dict(events), "calibration": {k: dict(v) for k, v in calibration.items()}}


def report(rows, seeds):
    by_group = defaultdict(dict)
    for row in rows:
        key = row["seed"], row["candidate_team"]
        if key in by_group[row["group"]]:
            raise ValueError("Duplicate game")
        by_group[row["group"]][key] = row
    keys = {(seed, team) for seed in seeds for team in (0, 1)}
    if set(by_group) != set(PROFILES) or any(set(g) != keys for g in by_group.values()):
        raise ValueError("Groups do not contain exactly the same seed and side assignments")
    summaries, blocks = {}, {}
    calibration = defaultdict(Counter)
    for profile in PROFILES:
        group = by_group[profile]
        counts = Counter(r["result"] for r in group.values())
        events = Counter()
        n_changed = 0
        for row in group.values():
            events.update(row["events"])
            n_changed += int(row["events"].get("overrides", 0) > 0)
            for kind, values in row["calibration"].items():
                calibration[kind].update(values)
        blocks[profile] = [sum(group[s, side]["score"] for side in (0, 1)) / 2 for s in seeds]
        summaries[profile] = {"games": len(group), "outcomes": dict(counts),
            "win_rate": counts["win"] / len(group),
            "score_rate": sum(blocks[profile]) / len(seeds), "games_with_override": n_changed,
            "events": dict(events)}
    comparisons = {}
    contrasts = [(p, "fixed") for p in PROFILES if p != "fixed"]
    contrasts += [("certain", "empty"), ("history", "state"), ("history", "certain")]
    for left, right in contrasts:
        key = f"{left}_minus_{right}"
        deltas = [a - b for a, b in zip(blocks[left], blocks[right])]
        comparisons[key] = {"score_delta": sum(deltas) / len(deltas),
                            "nonzero_pairs": sum(x != 0 for x in deltas),
                            "paired95_bootstrap": bootstrap(deltas, stable_seed(key))}
    return {"groups": summaries, "contrasts": comparisons,
            "calibration_on_common_fixed_states": {
               name: {**v, "brier": v["squared_error"] / v["n"]} for name, v in calibration.items()},
            "interval_scope": "Exploratory seed-block intervals; no multiple-testing adjustment."}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--pairs", type=int, default=400)
    parser.add_argument("--seed", type=int, default=380920000)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if min(args.pairs, args.workers) < 1 or args.seed < 0:
        parser.error("Invalid pair, worker, or seed setting")
    if args.resume != (args.out / "config.json").is_file():
        parser.error("Use --resume only with an existing configuration; choose a new directory for a fresh run")
    seeds = range(args.seed, args.seed + args.pairs)
    jobs = [{"group": profile, "seed": s, "team": team}
            for profile in PROFILES for s in seeds for team in (0, 1)]
    rows = run_matched(args.out, {"ruleset": "v0.3", "profiles": list(PROFILES),
        "threshold": THRESHOLD, "seed": args.seed, "pairs": args.pairs}, jobs,
        play_game, workers=args.workers, resume=args.resume)
    result = report(rows, seeds)
    atomic_json(args.out / "duel_report.json", result)
    for name, group in result["groups"].items():
        print(name, group["win_rate"], group["games_with_override"], group["events"], flush=True)


if __name__ == "__main__":
    main()
