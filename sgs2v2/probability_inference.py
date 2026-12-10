"""Small inference API for the simplified Sanguosha probability baseline.

The API accepts only card counts already known to the acting player. It never
accepts or reads ground-truth hidden hands/audit labels.
"""
from __future__ import annotations
import json
import math
from pathlib import Path
from typing import Any


def probability_at_least_one(unseen_total: int, card_count: int, hand_size: int) -> float:
    """Hypergeometric probability that a hidden hand contains >=1 target card."""
    if min(unseen_total, card_count, hand_size) < 0:
        raise ValueError("Counts and hand size must be non-negative")
    if card_count > unseen_total:
        raise ValueError("Target-card count exceeds unseen-card total")
    if hand_size == 0 or card_count == 0 or unseen_total == 0:
        return 0.0
    if hand_size > unseen_total:
        raise ValueError("Hand size exceeds unseen-card total")
    # Compute P(no target card) as a product to avoid huge integer combinations.
    no_target = 1.0
    for i in range(hand_size):
        no_target *= (unseen_total - card_count - i) / (unseen_total - i)
        if no_target <= 0.0:
            return 1.0
    return min(1.0, max(0.0, 1.0 - no_target))


def apply_platt(probability: float, parameters: dict[str, float]) -> float:
    """Apply sigmoid(scale * logit(p) + bias) using fitted card parameters."""
    if not 0.0 <= probability <= 1.0:
        raise ValueError("Probability must be in [0, 1]")
    if probability in (0.0, 1.0):
        return probability
    p = min(1.0 - 1e-6, max(1e-6, probability))
    logit = math.log(p / (1.0 - p))
    z = parameters["scale"] * logit + parameters["bias"]
    z = max(-30.0, min(30.0, z))
    return 1.0 / (1.0 + math.exp(-z))


def load_calibrator(path: str | Path) -> dict[str, Any]:
    """Load a fitted calibrator JSON; callers should verify its data provenance."""
    model = json.loads(Path(path).read_text(encoding="utf-8"))
    if model.get("schema_version") not in (1, 2) or not isinstance(model.get("cards"), dict):
        raise ValueError("Unsupported or malformed calibrator file")
    return model


def estimate_hand_beliefs(
    unseen_counts: dict[str, int],
    hand_size: int,
    card_types: tuple[str, ...] = ("dodge", "peach"),
    calibrator: dict[str, Any] | None = None,
) -> dict[str, float]:
    """Estimate per-card presence probability from a viewer's unseen-card pool.

    `unseen_counts` must exclude the viewer's own cards and all publicly known
    cards. The exchangeability assumption is approximate; this baseline does
    not track privately known cards acquired through past hidden transfers.
    """
    if hand_size < 0:
        raise ValueError("Hand size must be non-negative")
    unseen_total = sum(unseen_counts.values())
    if any(v < 0 for v in unseen_counts.values()):
        raise ValueError("Unseen card counts must be non-negative")
    if hand_size > unseen_total:
        raise ValueError("Hand size exceeds unseen-card total")
    result = {}
    for card in card_types:
        if card not in unseen_counts:
            raise KeyError(f"Missing unseen-card count for {card!r}")
        p = probability_at_least_one(unseen_total, unseen_counts[card], hand_size)
        if calibrator is not None and card in calibrator["cards"]:
            p = apply_platt(p, calibrator["cards"][card])
        result[card] = p
    return result


def estimate_hand_beliefs_with_knowledge(
    unseen_counts: dict[str, int],
    hand_sizes: dict[int, int],
    known_by_seat: dict[int, dict[str, int]],
    target_seats: tuple[int, ...],
    card_types: tuple[str, ...] = ("dodge", "peach"),
    calibrator: dict[str, Any] | None = None,
) -> dict[int, dict[str, float]]:
    """Estimate hidden-hand probabilities conditioned on exact known cards.

    `known_by_seat` must contain only identities guaranteed by the acting
    player's visible history. It may include known cards in an ally's hand;
    those cards are removed from the unknown pool even though the ally is not
    among `target_seats`.
    """
    from .private_card_knowledge import condition_hypergeometric_belief

    result: dict[int, dict[str, float]] = {}
    for seat in target_seats:
        per_card = {}
        for card in card_types:
            p = condition_hypergeometric_belief(
                unseen_counts, hand_sizes, known_by_seat, seat, card
            )
            if calibrator is not None and card in calibrator["cards"]:
                p = apply_platt(p, calibrator["cards"][card])
            per_card[card] = p
        result[seat] = per_card
    return result
