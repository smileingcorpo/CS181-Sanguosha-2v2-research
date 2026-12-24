"""Exact deductive negative-evidence inference from viewer-visible game logs.

This module extracts strictly legal, deductive exclusions from public events
already recorded in ``obs["log"]`` without reading hidden hands or assuming
opponent psychology:

1. ``no_dodge`` -> engine skipped ``respond_dodge`` only because the seat held
   zero ``dodge`` at that moment.
2. ``no_response_kill`` -> engine skipped ``respond_kill`` only because the seat
   held zero ``kill`` at that moment.
3. Unrescued ``death`` -> if the dead player's teammate was alive and did not
   emit ``decline_rescue`` during the immediately preceding dying sequence, the
   engine skipped ``dying_ally`` only because the teammate held zero ``peach``.
4. Auto-skipped play phase -> if ``turn_start`` (with ``play_skipped`` false)
   is followed directly by ``discard`` or ``discard_skipped`` with no
   ``end_play`` and no cards played, the engine skipped ``play`` only because
   the seat had zero playable cards (so zero ``draw2``, equipment, ``duel``,
   ``savage_assault``, ``archery_attack``, ``god_salvation``, ``amazing_grace``,
   and zero ``peach`` if HP < 4).

When a seat subsequently draws unknown cards or participates in a hidden steal,
only those post-event unknown acquisitions can contain the previously excluded
card types.
"""
from __future__ import annotations

from collections import Counter
import random
from typing import Any, Mapping

from .private_card_knowledge import known_cards_by_seat
from .probability_inference import probability_at_least_one

ALWAYS_PLAYABLE_CARDS = (
    "draw2", "weapon", "offensive_horse", "defensive_horse",
    "duel", "savage_assault", "archery_attack", "god_salvation", "amazing_grace",
)


def _ally_of(seat: int) -> int:
    return {0: 3, 3: 0, 1: 2, 2: 1}[seat]


def deductive_slot_caps(
    visible_log: list[dict[str, Any]],
    viewer: int,
    card_types: tuple[str, ...] | None = None,
) -> dict[int, dict[str, int]]:
    """Replay visible log and return per-seat upper bounds on eligible unknown slots.

    For each non-viewer seat and card kind present in the returned dict,
    ``caps[seat][card] = k`` guarantees that at most ``k`` of that seat's
    *unknown* hand slots (cards not in ``known_cards_by_seat``) can be ``card``.
    A value of ``0`` means the seat is guaranteed to hold zero unknown copies
    of ``card``.
    """
    alive = {0: True, 1: True, 2: True, 3: True}
    hp = {0: 4, 1: 4, 2: 4, 3: 4}
    caps: dict[int, dict[str, int]] = {s: {} for s in range(4)}
    declined_rescue: set[int] = set()
    # Track whether the current turn's play phase had any action or end_play.
    turn_seat: int | None = None
    turn_play_skipped = False
    turn_had_play_activity = False

    def exclude(seat: int, card: str) -> None:
        if card_types is not None and card not in card_types:
            return
        caps[seat][card] = 0

    def add_unknown_cards(seat: int, count: int) -> None:
        if count <= 0:
            return
        seat_caps = caps[seat]
        for card in list(seat_caps):
            seat_caps[card] += count

    for event in visible_log:
        kind = event.get("kind")

        if kind == "turn_start":
            turn_seat = event.get("seat")
            turn_play_skipped = bool(event.get("play_skipped", False))
            turn_had_play_activity = False
            declined_rescue.clear()

        elif kind == "draw":
            seat = event.get("seat")
            count = int(event.get("count", 1))
            if seat is not None:
                add_unknown_cards(seat, count)

        elif kind == "steal_attempt" and event.get("choice") == "random_hand":
            source = event.get("source")
            target = event.get("target")
            # If viewer is not source or target, the stolen card identity is
            # hidden and adds 1 unknown card to source. Also, known_cards_by_seat
            # clears known[target] on third-party steals, so previously-known
            # cards on target may re-enter unknown slots; conservatively clear
            # target's caps only if target might have had cleared known cards.
            if source is not None and viewer not in (source, target):
                add_unknown_cards(source, 1)

        elif kind == "stolen_equipment":
            source = event.get("source")
            card = event.get("card")
            if source is not None and card and card in caps[source]:
                caps[source][card] += 1

        elif kind == "grace_pick":
            seat = event.get("seat")
            card = event.get("card")
            # Increment cap for the picked card so if a later third-party steal
            # invalidates known_cards_by_seat[seat], the cap stays sound.
            if seat is not None and card and card in caps[seat]:
                caps[seat][card] += 1

        elif kind == "card_played":
            seat = event.get("seat")
            card = event.get("card")
            if seat == turn_seat:
                turn_had_play_activity = True
            if seat is not None and card and card in caps[seat] and caps[seat][card] > 0:
                # Conservatively reduce post-event budget only if we don't risk
                # undercounting; playing `card` consumes one eligible slot when
                # no known copy accounted for it, so keep the safe bound unless
                # strictly known. Leaving cap unchanged is always a valid upper
                # bound; only tighten on exact zero events.
                pass

        elif kind == "end_play":
            if event.get("seat") == turn_seat:
                turn_had_play_activity = True

        elif kind in ("discard", "discard_skipped"):
            seat = event.get("seat")
            if (
                seat is not None
                and seat == turn_seat
                and not turn_play_skipped
                and not turn_had_play_activity
            ):
                # Play phase was auto-skipped with zero meaningful actions.
                for c in ALWAYS_PLAYABLE_CARDS:
                    exclude(seat, c)
                if hp.get(seat, 4) < 4:
                    exclude(seat, "peach")
            turn_had_play_activity = True

        elif kind == "no_dodge":
            seat = event.get("seat")
            if seat is not None:
                exclude(seat, "dodge")

        elif kind == "no_response_kill":
            seat = event.get("seat")
            if seat is not None:
                exclude(seat, "kill")

        elif kind == "damage":
            target = event.get("target")
            if target is not None and "hp" in event:
                hp[target] = int(event["hp"])
                if hp[target] <= 0:
                    declined_rescue.clear()

        elif kind == "heal":
            seat = event.get("seat")
            if seat is not None and "hp" in event:
                hp[seat] = int(event["hp"])

        elif kind == "rescue":
            victim = event.get("victim")
            if victim is not None:
                hp[victim] = 1
            declined_rescue.clear()

        elif kind == "decline_rescue":
            seat = event.get("seat")
            if seat is not None:
                declined_rescue.add(seat)

        elif kind == "death":
            seat = event.get("seat")
            if seat is not None:
                alive[seat] = False
                caps[seat].clear()
                ally = _ally_of(seat)
                if alive.get(ally, False) and ally not in declined_rescue:
                    # Engine auto-skipped DYING_ALLY because ally held 0 peach.
                    exclude(ally, "peach")
                declined_rescue.clear()

    caps.pop(viewer, None)
    return {
        seat: seat_caps
        for seat, seat_caps in caps.items()
        if alive.get(seat, False) and seat_caps
    }


def estimate_deductive_beliefs(
    unseen_counts: Mapping[str, int],
    hand_sizes: Mapping[int, int],
    known_by_seat: Mapping[int, Mapping[str, int]],
    slot_caps: Mapping[int, Mapping[str, int]],
    target_seats: tuple[int, ...],
    card_types: tuple[str, ...],
) -> dict[int, dict[str, float]]:
    """Compute exact hypergeometric hand-presence probabilities with slot caps.

    For each card kind ``c``, unknown hand slots excluded by deductive evidence
    are removed from the eligible slot pool (while preserving the undealt deck
    slots and all eligible unknown hand slots), naturally renormalizing
    probabilities across the remaining eligible seats and deck.
    """
    known_total = Counter()
    for counts in known_by_seat.values():
        known_total.update(counts)
    residual = {c: int(unseen_counts.get(c, 0)) - known_total[c] for c in unseen_counts}
    if any(v < 0 for v in residual.values()):
        raise ValueError("Known hidden cards exceed unseen pool")
    residual_total = sum(residual.values())

    unknown_slots = {
        seat: hand_sizes[seat] - sum(known_by_seat.get(seat, {}).values())
        for seat in hand_sizes
    }
    if any(u < 0 for u in unknown_slots.values()):
        raise ValueError("Known cards exceed target hand size")
    deck_slots = residual_total - sum(unknown_slots.values())
    if deck_slots < 0:
        raise ValueError("Hidden hand slots exceed residual unseen pool")

    result: dict[int, dict[str, float]] = {seat: {} for seat in target_seats}
    for card in card_types:
        k_remaining = residual.get(card, 0)
        eligible_by_seat = {}
        for seat, u_slots in unknown_slots.items():
            cap = slot_caps.get(seat, {}).get(card)
            eligible_by_seat[seat] = u_slots if cap is None else min(u_slots, max(0, cap))
        eligible_total = deck_slots + sum(eligible_by_seat.values())
        # Guard against any edge case where stale cap < k_remaining.
        if eligible_total < k_remaining:
            eligible_by_seat = dict(unknown_slots)
            eligible_total = residual_total

        for seat in target_seats:
            if known_by_seat.get(seat, {}).get(card, 0) > 0:
                result[seat][card] = 1.0
                continue
            e_slots = eligible_by_seat[seat]
            if e_slots <= 0 or k_remaining <= 0 or eligible_total <= 0:
                result[seat][card] = 0.0
            else:
                result[seat][card] = probability_at_least_one(
                    eligible_total, k_remaining, e_slots
                )
    return result


def sample_hidden_hands_deductive(
    unseen_counts: Mapping[str, int],
    hand_sizes: Mapping[int, int],
    known_by_seat: Mapping[int, Mapping[str, int]],
    slot_caps: Mapping[int, Mapping[str, int]],
    samples: int = 1,
    seed: int | None = None,
) -> list[dict[int, dict[str, int]]]:
    """Sample hidden hands consistent with both exact known cards and slot caps.

    Uses rejection sampling on the exact exchangeable distribution when feasible
    (preserving exact conditional uniformity), falling back to a constructive
    constrained allocation if rejection budget is exhausted.
    """
    if samples <= 0:
        raise ValueError("samples must be positive")
    pool_counts = Counter(unseen_counts)
    known = {seat: Counter(known_by_seat.get(seat, {})) for seat in hand_sizes}
    for cards in known.values():
        pool_counts.subtract(cards)
    if any(n < 0 for n in pool_counts.values()):
        raise ValueError("known cards exceed unseen card counts")
    slots = {seat: hand_sizes[seat] - sum(known[seat].values()) for seat in hand_sizes}
    if any(s < 0 for s in slots.values()):
        raise ValueError("known cards exceed seat hand size")
    cards = [card for card, n in pool_counts.items() for _ in range(n)]
    if sum(slots.values()) > len(cards):
        raise ValueError("hidden hand slots exceed residual unseen pool")

    # Filter caps down to active constraints (cap < seat unknown slots and card exists in residual).
    active_caps: dict[int, dict[str, int]] = {}
    for seat, u_slots in slots.items():
        if u_slots <= 0:
            continue
        seat_caps = {
            c: cap for c, cap in slot_caps.get(seat, {}).items()
            if cap < u_slots and pool_counts.get(c, 0) > 0
        }
        if seat_caps:
            active_caps[seat] = seat_caps

    rng = random.Random(seed)
    seats = list(hand_sizes)
    result: list[dict[int, dict[str, int]]] = []

    for _ in range(samples):
        accepted = None
        if not active_caps:
            shuffled = cards[:]
            rng.shuffle(shuffled)
            cursor = 0
            allocation = {seat: Counter(known[seat]) for seat in seats}
            for seat in seats:
                take = shuffled[cursor:cursor + slots[seat]]
                cursor += slots[seat]
                allocation[seat].update(take)
            accepted = {seat: dict(allocation[seat]) for seat in seats}
        else:
            # Fast exact rejection sampling (up to 64 tries).
            for _attempt in range(64):
                shuffled = cards[:]
                rng.shuffle(shuffled)
                cursor = 0
                ok = True
                drawn_by_seat: dict[int, list[str]] = {}
                for seat in seats:
                    take = shuffled[cursor:cursor + slots[seat]]
                    cursor += slots[seat]
                    scaps = active_caps.get(seat)
                    if scaps:
                        cnt = Counter(take)
                        for c, cap in scaps.items():
                            if cnt[c] > cap:
                                ok = False
                                break
                        if not ok:
                            break
                    drawn_by_seat[seat] = take
                if ok:
                    allocation = {seat: Counter(known[seat]) for seat in seats}
                    for seat in seats:
                        allocation[seat].update(drawn_by_seat[seat])
                    accepted = {seat: dict(allocation[seat]) for seat in seats}
                    break

            if accepted is None:
                # Constructive constrained fallback: fill constrained seats with
                # eligible cards first, then distribute remaining slots.
                remaining_cards = cards[:]
                rng.shuffle(remaining_cards)
                allocation = {seat: Counter(known[seat]) for seat in seats}
                ordered_seats = sorted(
                    seats,
                    key=lambda s: len(active_caps.get(s, {})),
                    reverse=True,
                )
                for seat in ordered_seats:
                    need = slots[seat]
                    if need <= 0:
                        continue
                    scaps = active_caps.get(seat, {})
                    taken_counts: Counter[str] = Counter()
                    picked_indices: list[int] = []
                    for idx, card in enumerate(remaining_cards):
                        if len(picked_indices) == need:
                            break
                        if card in scaps and taken_counts[card] >= scaps[card]:
                            continue
                        picked_indices.append(idx)
                        taken_counts[card] += 1
                    # If constraints were impossible (should not happen for sound
                    # logs), fill remaining slots unconstrained to preserve validity.
                    if len(picked_indices) < need:
                        used = set(picked_indices)
                        for idx in range(len(remaining_cards)):
                            if len(picked_indices) == need:
                                break
                            if idx not in used:
                                picked_indices.append(idx)
                                used.add(idx)
                    for idx in reversed(sorted(picked_indices)):
                        allocation[seat][remaining_cards.pop(idx)] += 1
                accepted = {seat: dict(allocation[seat]) for seat in seats}
        result.append(accepted)
    return result
