"""Paired seed-swapped v0.3 benchmark for enhanced beliefs, search, and ISMCTS.

Uses Python standard library only (multiprocessing + seed-block bootstrap) so it
is directly reproducible without optional ML packages.
"""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
import math
from pathlib import Path
import random
import time
from typing import Any

from sgs2v2.engine import Game, card_kind_counts
from sgs2v2.agents.baselines.fixed import FixedRuleAgent
from sgs2v2.agents.mcts.enhanced import (
    EnhancedInformationSetMCTSAgent,
    TimedEnhancedISMCTSAgent,
)
from sgs2v2.agents.mcts.guided import RuleGuidedInformationSetMCTSAgent
from sgs2v2.agents.probability.agent import observe_beliefs, visible_unseen_counts
from sgs2v2.agents.probability.structured_fixed import (
    StructuralParams,
    StructuredProbabilityFixedAgent,
)
from sgs2v2.agents.rollout.timed import TimedRuleGuidedInformationSetMCTSAgent
from sgs2v2.agents.search.agent import BeliefSearchAgent
from sgs2v2.inference.behavioral_beliefs import (
    deductive_slot_caps,
    estimate_deductive_beliefs,
)
from sgs2v2.inference.private_card_knowledge import known_cards_by_seat


def make_agent(spec: dict[str, Any], seed: int):
    kind = spec["kind"]
    if kind == "fixed":
        return FixedRuleAgent()
    if kind == "structure_111":
        return StructuredProbabilityFixedAgent(
            StructuralParams(True, True, False, True),
            samples=spec.get("samples", 32),
            seed=seed,
            deductive=spec.get("deductive", False),
        )
    if kind == "prior_rule_mcts":
        return RuleGuidedInformationSetMCTSAgent(
            budget=spec.get("budget", 4096),
            horizon=spec.get("horizon", 128),
            seed=seed,
            evaluator=spec.get("evaluator", "material"),
            root_prior_strength=spec.get("root_prior_strength", 1.0),
        )
    if kind == "enhanced_mcts":
        return EnhancedInformationSetMCTSAgent(
            budget=spec.get("budget", 4096),
            horizon=spec.get("horizon", 128),
            seed=seed,
            evaluator=spec.get("evaluator", "material_judgment"),
            root_prior_strength=spec.get("root_prior_strength", 1.0),
            deductive=spec.get("deductive", True),
            prior_ordered_expansion=spec.get("prior_ordered_expansion", True),
        )
    if kind == "timed_rule_mcts":
        return TimedRuleGuidedInformationSetMCTSAgent(
            seconds=spec.get("seconds", 0.15),
            horizon=spec.get("horizon", 128),
            seed=seed,
            evaluator=spec.get("evaluator", "material"),
        )
    if kind == "timed_enhanced_mcts":
        return TimedEnhancedISMCTSAgent(
            seconds=spec.get("seconds", 0.15),
            horizon=spec.get("horizon", 128),
            seed=seed,
            evaluator=spec.get("evaluator", "material_judgment"),
            root_prior_strength=spec.get("root_prior_strength", 1.0),
            deductive=spec.get("deductive", True),
            prior_ordered_expansion=spec.get("prior_ordered_expansion", True),
        )
    if kind == "search":
        return BeliefSearchAgent(
            depth=spec.get("depth", 3),
            samples=spec.get("samples", 4),
            seed=seed,
            evaluator=spec.get("evaluator", "material_judgment"),
        )
    raise ValueError(f"Unknown agent spec: {spec}")


def play_pair(job: tuple[str, int, dict[str, Any], dict[str, Any]]) -> dict[str, Any]:
    match_name, seed, cand_spec, opp_spec = job
    outcomes = []
    cand_time = 0.0
    cand_decisions = 0
    cand_nonforced = 0
    cand_sims = 0
    opp_time = 0.0
    opp_decisions = 0
    opp_nonforced = 0
    opp_sims = 0

    for cand_team in (0, 1):
        game = Game(seed, ruleset="v0.3")
        cand = make_agent(cand_spec, seed * 17 + cand_team * 1009 + 3)
        opp = make_agent(opp_spec, seed * 17 + (1 - cand_team) * 1009 + 7)
        while not game.terminal:
            seat = game.current
            obs = game.observe(seat)
            is_cand = game.players[seat]["team"] == cand_team
            agent = cand if is_cand else opp
            t0 = time.perf_counter()
            action = agent.choose_action(obs)
            dt = time.perf_counter() - t0
            nonforced = len(obs["legal_actions"]) > 1
            sims = getattr(getattr(agent, "last_stats", None), "simulations", 0)
            if is_cand:
                cand_time += dt
                cand_decisions += 1
                cand_nonforced += int(nonforced)
                cand_sims += sims
            else:
                opp_time += dt
                opp_decisions += 1
                opp_nonforced += int(nonforced)
                opp_sims += sims
            game.step(action, return_obs=False)
        win = 1 if game.winner == cand_team else 0
        draw = 1 if game.winner is None else 0
        score = 1.0 if win else (0.5 if draw else 0.0)
        outcomes.append({"team": cand_team, "win": win, "draw": draw, "score": score, "turns": game.turn_count})
    return {
        "match": match_name,
        "seed": seed,
        "outcomes": outcomes,
        "cand_time": cand_time,
        "cand_decisions": cand_decisions,
        "cand_nonforced": cand_nonforced,
        "cand_sims": cand_sims,
        "opp_time": opp_time,
        "opp_decisions": opp_decisions,
        "opp_nonforced": opp_nonforced,
        "opp_sims": opp_sims,
    }


def paired_bootstrap_ci(pair_scores: list[float], reps: int = 3000, seed: int = 20261224) -> list[float]:
    if not pair_scores:
        return [0.0, 0.0]
    rng = random.Random(seed)
    n = len(pair_scores)
    means = []
    for _ in range(reps):
        s = sum(pair_scores[rng.randrange(n)] for _ in range(n)) / n
        means.append(s)
    means.sort()
    return [round(means[int(0.025 * reps)], 4), round(means[int(0.975 * reps)], 4)]


def summarize_match(rows: list[dict[str, Any]]) -> dict[str, Any]:
    wins = sum(o["win"] for r in rows for o in r["outcomes"])
    draws = sum(o["draw"] for r in rows for o in r["outcomes"])
    games = sum(len(r["outcomes"]) for r in rows)
    losses = games - wins - draws
    pair_win_rates = [sum(o["win"] for o in r["outcomes"]) / 2.0 for r in rows]
    pair_score_rates = [sum(o["score"] for o in r["outcomes"]) / 2.0 for r in rows]
    cand_time = sum(r["cand_time"] for r in rows)
    cand_dec = sum(r["cand_decisions"] for r in rows)
    cand_nf = sum(r["cand_nonforced"] for r in rows)
    cand_sims = sum(r["cand_sims"] for r in rows)
    opp_time = sum(r["opp_time"] for r in rows)
    opp_nf = sum(r["opp_nonforced"] for r in rows)
    opp_sims = sum(r["opp_sims"] for r in rows)
    return {
        "pairs": len(rows),
        "games": games,
        "wins": wins,
        "draws": draws,
        "losses": losses,
        "win_rate": round(wins / games, 4),
        "score_rate": round((wins + 0.5 * draws) / games, 4),
        "win_rate_ci95": paired_bootstrap_ci(pair_win_rates),
        "score_rate_ci95": paired_bootstrap_ci(pair_score_rates),
        "cand_ms_per_nonforced": round(1000.0 * cand_time / max(1, cand_nf), 2),
        "cand_sims_per_nonforced": round(cand_sims / max(1, cand_nf), 2),
        "opp_ms_per_nonforced": round(1000.0 * opp_time / max(1, opp_nf), 2),
        "opp_sims_per_nonforced": round(opp_sims / max(1, opp_nf), 2),
        "cand_total_seconds": round(cand_time, 2),
        "cand_decisions": cand_dec,
    }


def run_belief_audit(num_games: int = 100, seed_start: int = 110000000) -> dict[str, Any]:
    eps = 1e-6

    def ll(p: float, y: float) -> float:
        p = min(1.0 - eps, max(eps, p))
        return -(y * math.log(p) + (1.0 - y) * math.log(1.0 - p))

    agent = FixedRuleAgent()
    brier_old: Counter[str] = Counter()
    brier_new: Counter[str] = Counter()
    ll_old: Counter[str] = Counter()
    ll_new: Counter[str] = Counter()
    n_obs: Counter[str] = Counter()
    contradictions = 0
    active_caps = 0

    for seed in range(seed_start, seed_start + num_games):
        g = Game(seed, ruleset="v0.3")
        while not g.terminal:
            seat = g.current
            obs = g.observe(seat)
            unseen = visible_unseen_counts(obs)
            hand_sizes = {p["seat"]: p["hand_count"] for p in obs["players"] if p["alive"] and p["seat"] != seat}
            known = known_cards_by_seat(obs["log"], seat)
            card_types = tuple(obs["card_counts"])
            caps = deductive_slot_caps(obs["log"], seat, card_types)

            for other, scaps in caps.items():
                if not g.players[other]["alive"]:
                    continue
                actual_u = card_kind_counts(g.players[other]["hand"]) - Counter(known.get(other, {}))
                u_slots = hand_sizes[other] - sum(known.get(other, {}).values())
                for c, cap in scaps.items():
                    if cap < u_slots:
                        active_caps += 1
                        if actual_u[c] > cap:
                            contradictions += 1

            old_b = observe_beliefs(obs, mode="history_plus_state")
            new_b = estimate_deductive_beliefs(unseen, hand_sizes, known, caps, tuple(hand_sizes), card_types)
            for other in hand_sizes:
                actual = card_kind_counts(g.players[other]["hand"])
                for c in ("dodge", "kill", "peach", "draw2"):
                    y = 1.0 if actual[c] > 0 else 0.0
                    brier_old[c] += (old_b[other][c] - y) ** 2
                    brier_new[c] += (new_b[other][c] - y) ** 2
                    ll_old[c] += ll(old_b[other][c], y)
                    ll_new[c] += ll(new_b[other][c], y)
                    n_obs[c] += 1
            g.step(agent.choose_action(obs), return_obs=False)

    cards_summary = {}
    for c in ("dodge", "kill", "peach", "draw2"):
        n = n_obs[c]
        cards_summary[c] = {
            "n": n,
            "brier_history_plus_state": round(brier_old[c] / n, 5),
            "brier_deductive": round(brier_new[c] / n, 5),
            "brier_delta": round((brier_new[c] - brier_old[c]) / n, 5),
            "logloss_history_plus_state": round(ll_old[c] / n, 5),
            "logloss_deductive": round(ll_new[c] / n, 5),
            "logloss_delta": round((ll_new[c] - ll_old[c]) / n, 5),
        }
    return {
        "games": num_games,
        "seed_start": seed_start,
        "active_caps_checked": active_caps,
        "contradictions": contradictions,
        "cards": cards_summary,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("generated_data/v03_enhanced_benchmark_20261224.json"))
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--struct-pairs", type=int, default=60)
    parser.add_argument("--mcts-pairs", type=int, default=30)
    parser.add_argument("--timed-pairs", type=int, default=30)
    parser.add_argument("--search-pairs", type=int, default=40)
    parser.add_argument("--seed", type=int, default=120000000)
    args = parser.parse_args()

    t0 = time.perf_counter()
    print("Running deductive belief audit (100 v0.3 games)...", flush=True)
    belief_audit = run_belief_audit(100, args.seed - 1000000)

    matchups = [
        # 1. Deductive beliefs on structure_111
        ("struct_deductive_vs_fixed", args.struct_pairs,
         {"kind": "structure_111", "samples": 32, "deductive": True}, {"kind": "fixed"}),
        ("struct_deductive_vs_struct_base", args.struct_pairs,
         {"kind": "structure_111", "samples": 32, "deductive": True},
         {"kind": "structure_111", "samples": 32, "deductive": False}),
        # 2. Fixed-bug Search (material_judgment d=4 s=4) vs FixedRuleAgent
        ("search_d4_mj_vs_fixed", args.search_pairs,
         {"kind": "search", "depth": 4, "samples": 4, "evaluator": "material_judgment"}, {"kind": "fixed"}),
        # 3. Equal step budget (budget=4096): EnhancedISMCTS vs prior_rule_material & vs Fixed & vs structure_111
        ("prior_rule_b4096_vs_fixed", args.mcts_pairs,
         {"kind": "prior_rule_mcts", "budget": 4096, "evaluator": "material", "root_prior_strength": 1.0},
         {"kind": "fixed"}),
        ("enhanced_mcts_b4096_vs_fixed", args.mcts_pairs,
         {"kind": "enhanced_mcts", "budget": 4096, "evaluator": "material_judgment", "root_prior_strength": 1.0, "deductive": True},
         {"kind": "fixed"}),
        ("enhanced_mcts_b4096_vs_struct111", args.mcts_pairs,
         {"kind": "enhanced_mcts", "budget": 4096, "evaluator": "material_judgment", "root_prior_strength": 1.0, "deductive": True},
         {"kind": "structure_111", "samples": 32, "deductive": False}),
        ("enhanced_mcts_b4096_vs_prior_rule_b4096", args.mcts_pairs,
         {"kind": "enhanced_mcts", "budget": 4096, "evaluator": "material_judgment", "root_prior_strength": 1.0, "deductive": True},
         {"kind": "prior_rule_mcts", "budget": 4096, "evaluator": "material", "root_prior_strength": 1.0}),
        # 4. Equal wall-clock budget (0.15s/decision): TimedEnhancedISMCTS vs TimedRuleGuidedISMCTS
        ("timed_enhanced_0.15s_vs_timed_rule_0.15s", args.timed_pairs,
         {"kind": "timed_enhanced_mcts", "seconds": 0.15, "evaluator": "material_judgment", "root_prior_strength": 1.0, "deductive": True},
         {"kind": "timed_rule_mcts", "seconds": 0.15, "evaluator": "material"}),
    ]

    results: dict[str, Any] = {}
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for idx, (name, pairs, cand_spec, opp_spec) in enumerate(matchups):
            seed_base = args.seed + idx * 10000
            jobs = [(name, seed_base + k, cand_spec, opp_spec) for k in range(pairs)]
            m0 = time.perf_counter()
            rows = list(pool.map(play_pair, jobs))
            summary = summarize_match(rows)
            summary["wall_seconds"] = round(time.perf_counter() - m0, 2)
            results[name] = summary
            print(
                f"  {name}: {summary['wins']}/{summary['draws']}/{summary['losses']} "
                f"win={summary['win_rate']*100:.2f}% CI95={summary['win_rate_ci95']} "
                f"cand={summary['cand_ms_per_nonforced']:.1f}ms/dec ({summary['cand_sims_per_nonforced']:.1f} sims) "
                f"opp={summary['opp_ms_per_nonforced']:.1f}ms/dec [{summary['wall_seconds']:.1f}s]",
                flush=True,
            )

    payload = {
        "ruleset": "v0.3",
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "belief_audit": belief_audit,
        "matchups": results,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved benchmark report to {args.out} ({payload['elapsed_seconds']:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
