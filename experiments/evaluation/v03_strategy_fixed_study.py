"""Seat-swapped screen for strategy overlays and fixed-information contrasts."""
import argparse
from collections import Counter
from pathlib import Path
import random
import time

from experiments.evaluation.matched_runner import atomic_json, run_matched
from sgs2v2.agents.baselines.fixed import FixedRuleAgent
from sgs2v2.agents.probability.strategy_fixed import StrategyFixedAgent
from sgs2v2.agents.probability.structured_fixed import StructuralParams, StructuredProbabilityFixedAgent
from sgs2v2.agents.search.agent import MAPHeuristicAgent
from sgs2v2.engine import Game

SCREEN = (
    ("reach.public", "fixed"), ("tempo.public", "fixed"),
    ("combat.public", "fixed"), ("reach_combat.public", "fixed"),
    ("all.public", "fixed"), ("all.marginal", "fixed"), ("all.map", "fixed"),
    ("all.marginal", "all.public"), ("all.map", "all.public"),
)
CONFIRM = (("all.public", "fixed"), ("all.marginal", "fixed"),
           ("all.map", "fixed"), ("all.marginal", "all.public"),
           ("all.map", "all.public"), ("all.marginal", "all.map"),
           ("structure_111", "fixed"), ("map_heuristic", "fixed"),
           ("all.marginal", "structure_111"), ("all.marginal", "map_heuristic"),
           ("reach_combat.public", "fixed"), ("combat.public", "fixed"))
CONTRASTS = tuple((f"all.{mode}_vs_fixed", "all.public_vs_fixed") for mode in ("marginal", "map"))


def agent(name, seed):
    if name == "fixed":
        return FixedRuleAgent()
    if name == "structure_111":
        return StructuredProbabilityFixedAgent(StructuralParams(open_candidates=True, joint_order=True,
                                                overflow=True, ordered_aoe=True), samples=32, seed=seed)
    if name == "map_heuristic":
        return MAPHeuristicAgent()
    return StrategyFixedAgent(*name.split("."))


def play(job, factory=agent):
    seed, team, a, b = (job[k] for k in ("seed", "candidate_team", "candidate", "opponent"))
    game = Game(seed, ruleset="v0.3")
    policies = [factory(a if p["team"] == team else b, seed*1009+p["seat"]*7919) for p in game.players]
    seconds, decisions, actions = 0., 0, Counter()
    for _ in range(10000):
        if game.terminal:
            break
        seat = game.current
        obs = game.observe(seat)
        if any(p["hand"] is not None for p in obs["players"] if p["seat"] != seat):
            raise AssertionError("Private observation boundary failed")
        start = time.perf_counter()
        chosen = policies[seat].choose_action(obs)
        if obs["team"] == team:
            seconds += time.perf_counter()-start
            decisions += 1
            actions[chosen["type"]] += 1
        if chosen not in obs["legal_actions"]:
            raise AssertionError("Illegal action")
        game.step(chosen, return_obs=False)
    else:
        raise AssertionError("Decision safety cap exceeded")
    if game.card_conservation() != Counter(game.card_counts):
        raise AssertionError("Card conservation failed")
    result = "draw" if game.winner is None else ("win" if game.winner == team else "loss")
    return {"group": job["group"], "seed": seed, "candidate_team": team,
            "result": result, "score": {"win": 1., "draw": .5, "loss": 0.}[result],
            "candidate_seconds": seconds, "candidate_decisions": decisions, "actions": dict(actions)}


def report_contrasts(rows):
    indexed = {}
    for r in rows:
        key = r["seed"], r["candidate_team"]
        group = indexed.setdefault(r["group"], {})
        if key in group:
            raise ValueError("Duplicate result")
        group[key] = int(r["result"] == "win")
    out = []
    for better, base in CONTRASTS:
        if not all(g in indexed for g in (better, base)):
            continue
        a, b = indexed[better], indexed[base]
        if a.keys() != b.keys() or len(a) != 2*len({s for s,t in a}) or any(t not in (0,1) for s,t in a):
            raise ValueError("Matched contrast requires both sides for every seed")
        diffs = [(sum(a[s,t]-b[s,t] for t in (0,1)))/2 for s in sorted({s for s,t in a})]
        rng = random.Random(5117)
        dist = sorted(sum(rng.choices(diffs, k=len(diffs)))/len(diffs) for _ in range(3000))
        out.append({"candidate": better, "control": base, "win_difference": sum(diffs)/len(diffs),
                    "paired_95_ci": [dist[75],dist[2924]] if len(diffs)>1 else None})
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--pairs", type=int, default=100)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--stage", choices=("screen", "confirm"), default="screen")
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()
    if args.pairs < 1 or args.workers < 1 or args.seed < 0:
        p.error("Positive pairs/workers and nonnegative seed required")
    groups = SCREEN if args.stage == "screen" else CONFIRM
    config = {"seed": args.seed, "pairs": args.pairs, "stage": args.stage, "ruleset": "v0.3",
              "groups": list(map(list, groups)), "swap_teams": True}
    jobs = [{"candidate": a, "opponent": b, "group": f"{a}_vs_{b}", "seed": seed, "candidate_team": team}
            for a,b in groups for seed in range(args.seed, args.seed+args.pairs) for team in (0,1)]
    rows = run_matched(args.out, config, jobs, play, workers=args.workers, resume=args.resume)
    atomic_json(args.out/"contrasts.json", report_contrasts(rows))


if __name__ == "__main__":
    main()
