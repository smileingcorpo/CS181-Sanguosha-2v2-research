"""Posterior sampling of hidden hands from viewer-visible card counts.

The sampler assumes unseen cards are exchangeable across all hidden hands and
undealt deck slots. Exact known cards are fixed to their known holders first.
"""
from __future__ import annotations
from collections import Counter
from functools import lru_cache
import math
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


def map_hidden_hands(
    unseen_counts: Mapping[str, int],
    hand_sizes: Mapping[int, int],
    known_by_seat: Mapping[int, Mapping[str, int]],
) -> dict[int, dict[str, int]]:
    """Return an exact joint MAP hand-count allocation under this module's prior.

    The prior is the same exchangeable-card model used by
    :func:`sample_hidden_hands`: after fixed known cards are removed, unseen
    physical cards are uniformly permuted among labelled hidden-hand slots and
    the undealt deck.  The MAP is over *card-kind counts* in each hand, not over
    physical-card identities.  Ties are resolved deterministically by input
    card/seat order.

    This computes one coherent joint allocation (and therefore preserves hand
    sizes and card conservation); it does not independently maximize marginal
    probabilities for each card kind.
    """
    pool = Counter(unseen_counts)
    if any(type(n) is not int or n < 0 for n in pool.values()):
        raise ValueError("unseen card counts must be non-negative integers")
    if not hand_sizes or any(type(n) is not int or n < 0 for n in hand_sizes.values()):
        raise ValueError("hand_sizes must contain non-negative integers")
    if any(seat not in hand_sizes for seat in known_by_seat):
        raise ValueError("known cards refer to a seat without a hidden hand")
    seats = tuple(hand_sizes)
    known = {seat: Counter(known_by_seat.get(seat, {})) for seat in seats}
    remaining_slots = []
    for seat in seats:
        if any(type(n) is not int or n < 0 for n in known[seat].values()):
            raise ValueError("known card counts must be non-negative integers")
        pool.subtract(known[seat])
        remaining = hand_sizes[seat] - sum(known[seat].values())
        if remaining < 0:
            raise ValueError(f"known cards exceed seat {seat}'s hand size")
        remaining_slots.append(remaining)
    if any(n < 0 for n in pool.values()):
        raise ValueError("known cards exceed unseen card counts")

    card_types = tuple(card for card in pool if pool[card] > 0)
    counts = tuple(pool[card] for card in card_types)
    if sum(remaining_slots) > sum(counts):
        raise ValueError("hidden hand slots exceed residual unseen pool")

    def allocations(total: int, caps: tuple[int, ...]):
        current = [0] * len(caps)
        def visit(index: int, left: int):
            if index == len(caps):
                yield tuple(current)
                return
            for amount in range(min(caps[index], left) + 1):
                current[index] = amount
                yield from visit(index + 1, left - amount)
        yield from visit(0, total)

    log_factorial = tuple(math.lgamma(i + 1) for i in range(max(counts, default=0) + 1))

    @lru_cache(maxsize=None)
    def solve(index: int, slots: tuple[int, ...]):
        if index == len(card_types):
            return (0.0, ()) if not any(slots) else (-math.inf, ())
        count = counts[index]
        best_score, best_choice = -math.inf, None
        for choice in allocations(count, slots):
            used = sum(choice)
            next_slots = tuple(slots[i] - choice[i] for i in range(len(slots)))
            tail_score, tail_choices = solve(index + 1, next_slots)
            # The omitted multinomial constants are identical for every
            # allocation. Remaining copies of this kind belong to the deck.
            score = tail_score - sum(log_factorial[n] for n in choice) - log_factorial[count - used]
            if score > best_score + 1e-12:
                best_score, best_choice = score, (choice,) + tail_choices
        return best_score, best_choice or ()

    _, choices = solve(0, tuple(remaining_slots))
    result = {seat: Counter(known[seat]) for seat in seats}
    for card, choice in zip(card_types, choices):
        for seat, amount in zip(seats, choice):
            if amount:
                result[seat][card] += amount
    return {seat: dict(cards) for seat, cards in result.items()}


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
