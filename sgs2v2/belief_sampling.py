"""Posterior sampling of hidden hands from viewer-visible card counts.

The sampler assumes unseen cards are exchangeable across all hidden hands and
undealt deck slots. Exact known cards are fixed to their known holders first.
"""
from __future__ import annotations
from collections import Counter
import random
from typing import Mapping


def sample_hidden_hands(
    unseen_counts: Mapping[str, int],
    hand_sizes: Mapping[int, int],
    known_by_seat: Mapping[int, Mapping[str, int]],
    samples: int = 1,
    seed: int | None = None,
) -> list[dict[int, dict[str, int]]]:
    """Draw posterior-completion samples; does not accept audit/true hands.

    ``unseen_counts`` includes cards in hidden hands plus the unknown draw pile,
    but excludes the viewer's hand and publicly located cards. ``known_by_seat``
    contains guaranteed card identities in hidden hands and is a subset of that
    unseen pool. Sampling is without replacement across every seat and sample.
    """
    if samples <= 0:
        raise ValueError("samples must be positive")
    if not hand_sizes or any(not isinstance(n, int) or n < 0 for n in hand_sizes.values()):
        raise ValueError("hand_sizes must contain non-negative integers")
    pool_counts = Counter(unseen_counts)
    if any(not isinstance(n, int) or n < 0 for n in pool_counts.values()):
        raise ValueError("unseen card counts must be non-negative integers")
    known = {seat: Counter(known_by_seat.get(seat, {})) for seat in hand_sizes}
    if any(seat not in hand_sizes for seat in known_by_seat):
        raise ValueError("known cards refer to a seat without a hidden hand")
    for cards in known.values():
        if any(not isinstance(n, int) or n < 0 for n in cards.values()):
            raise ValueError("known card counts must be non-negative integers")
        pool_counts.subtract(cards)
    if any(n < 0 for n in pool_counts.values()):
        raise ValueError("known cards exceed unseen card counts")
    slots = {}
    for seat, size in hand_sizes.items():
        known_count = sum(known[seat].values())
        if known_count > size:
            raise ValueError(f"known cards exceed seat {seat}'s hand size")
        slots[seat] = size - known_count
    cards = [card for card, n in pool_counts.items() for _ in range(n)]
    if sum(slots.values()) > len(cards):
        raise ValueError("hidden hand slots exceed residual unseen pool")
    rng = random.Random(seed)
    result = []
    seats = list(hand_sizes)
    for _ in range(samples):
        shuffled = cards[:]
        rng.shuffle(shuffled)
        cursor = 0
        allocation = {seat: Counter(known[seat]) for seat in seats}
        for seat in seats:
            take = shuffled[cursor:cursor + slots[seat]]
            cursor += slots[seat]
            allocation[seat].update(take)
        result.append({seat: dict(allocation[seat]) for seat in seats})
    return result


def estimate_event_probability(
    sampled_hands: list[dict[int, dict[str, int]]],
    predicate,
) -> dict[str, float | int]:
    """Summarize a boolean event over posterior samples with a Wilson 95% CI."""
    if not sampled_hands:
        raise ValueError("at least one posterior sample is required")
    n = len(sampled_hands)
    hits = sum(bool(predicate(hand)) for hand in sampled_hands)
    p = hits / n
    z = 1.959963984540054
    den = 1 + z*z/n
    center = (p + z*z/(2*n)) / den
    radius = z * ((p*(1-p)/n + z*z/(4*n*n)) ** 0.5) / den
    return {"hits": hits, "samples": n, "probability": p,
            "ci95_low": max(0.0, center-radius), "ci95_high": min(1.0, center+radius)}
