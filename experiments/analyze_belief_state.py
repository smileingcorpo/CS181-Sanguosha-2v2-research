"""Run an information-safe posterior analysis and optional transparent scoring.

Input JSON contains only viewer-known counts, hand sizes, and optional candidate
utilities. It must not contain ground-truth hands or audit labels.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
from sgs2v2.belief_sampling import sample_hidden_hands, estimate_event_probability
from sgs2v2.private_card_knowledge import condition_hypergeometric_belief
from sgs2v2.action_value import response_probability, rank_binary_response_actions

FORBIDDEN = {"hidden_opponent_hands", "true_hands", "audit_label", "ground_truth"}


def analyze(spec: dict, samples: int = 10000, seed: int = 2026) -> dict:
    leaked = FORBIDDEN.intersection(spec)
    if leaked:
        raise ValueError(f"Input contains audit-only fields: {sorted(leaked)}")
    unseen = spec["unseen_counts"]
    sizes = {int(k): int(v) for k, v in spec["hand_sizes"].items()}
    known = {int(k): {c: int(n) for c, n in v.items()}
             for k, v in spec.get("known_by_seat", {}).items()}
    target_seats = tuple(int(s) for s in spec.get("target_seats", sizes))
    card_types = tuple(spec.get("card_types", ("dodge", "peach")))
    exact = {str(seat): {card: condition_hypergeometric_belief(
        unseen, sizes, known, seat, card) for card in card_types} for seat in target_seats}
    draws = sample_hidden_hands(unseen, sizes, known, samples=samples, seed=seed)
    sampled = {str(seat): {card: estimate_event_probability(
        draws, lambda hand, s=seat, c=card: hand[s].get(c, 0) > 0)
        for card in card_types} for seat in target_seats}
    result = {"samples": samples, "seed": seed, "exact_marginals": exact,
              "monte_carlo_marginals": sampled,
              "assumption": "Residual unseen cards are exchangeable across hidden hands and draw pile."}
    if "candidates" in spec:
        p_use = spec.get("p_uses_if_holding", {})
        response_ps = {}
        for candidate in spec["candidates"]:
            seat, card = int(candidate["target_seat"]), candidate["response_card"]
            response_ps[candidate["id"]] = response_probability(exact[str(seat)][card], p_use[candidate["id"]])
        result["ranked_candidates"] = rank_binary_response_actions(spec["candidates"], response_ps)
        result["candidate_model_note"] = "Expected utility is only as meaningful as caller-supplied outcome values and conditional-use rates."
    return result


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("input", type=Path)
    ap.add_argument("--samples", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    result = analyze(json.loads(args.input.read_text(encoding="utf-8-sig")), args.samples, args.seed)
    rendered = json.dumps(result, ensure_ascii=False, indent=2)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(rendered+"\n", encoding="utf-8")
    print(rendered)

if __name__ == "__main__": main()
