"""Conservative tracking of card identities known in other players' hands."""
from __future__ import annotations
from collections import Counter, defaultdict
from typing import Any


def known_cards_by_seat(visible_log: list[dict[str, Any]], viewer: int) -> dict[int, dict[str, int]]:
    """Replay viewer-visible history and return guaranteed known cards by holder.

    Hidden steals involving neither viewer are represented by public
    ``steal_attempt`` events; those invalidate exact-card knowledge about the
    target's hand conservatively. A steal involving the viewer includes the
    private ``stolen_hand`` event and can be tracked exactly.
    """
    known: dict[int, Counter[str]] = defaultdict(Counter)
    has_exact_acquisitions = False
    for event in visible_log:
        kind = event.get("kind")
        if kind in ("grace_pick", "stolen_equipment", "stolen_hand") and event.get("card_info"):
            has_exact_acquisitions = True
        if kind == "card_played":
            seat, card = event.get("seat"), event.get("card")
            if seat is not None and card:
                known[seat][card] = max(0, known[seat][card] - 1)
        elif kind == "dismantled_hand":
            seat, card = event.get("target"), event.get("card")
            if seat is not None and card:
                known[seat][card] = max(0, known[seat][card] - 1)
        elif kind == "discard":
            seat = event.get("seat")
            if seat is not None:
                for card in event.get("cards", []):
                    known[seat][card] = max(0, known[seat][card] - 1)
        elif kind == "steal_attempt" and event.get("choice") == "random_hand":
            source, target = event.get("source"), event.get("target")
            # For a non-participant the card identity is hidden. Since one
            # unknown card may have left the target, discard exact guarantees.
            if viewer not in (source, target) and target is not None:
                known[target].clear()
        elif kind == "stolen_hand":
            source, target, card = event.get("source"), event.get("target"), event.get("card")
            if target is not None and card:
                known[target][card] = max(0, known[target][card] - 1)
            # A victim knows the exact card now held by the opponent. The
            # source instead knows it as part of their own hand, not hidden.
            if viewer == target and source != viewer and source is not None and card:
                known[source][card] += 1
        elif kind == "stolen_equipment":
            source, card = event.get("source"), event.get("card")
            if source is not None and source != viewer and card:
                known[source][card] += 1
        elif kind == "grace_pick":
            seat, card = event.get("seat"), event.get("card")
            if seat is not None and card and seat != viewer:
                known[seat][card] += 1
        elif kind == "death":
            seat = event.get("seat")
            if seat is not None:
                known[seat].clear()
    if has_exact_acquisitions:
        from sgs2v2.physical import known_physical_cards_by_seat

        # A v0.3 player may play a different copy of the known card kind.
        # Keep the stronger lower bound without double-counting the evidence.
        for seat, cards in known_physical_cards_by_seat(visible_log, viewer).items():
            known[seat] |= Counter(card.kind for card in cards.values())
    return {seat: {card: count for card, count in cards.items() if count > 0}
            for seat, cards in known.items() if seat != viewer and any(count > 0 for count in cards.values())}


def condition_hypergeometric_belief(
    unseen_counts: dict[str, int],
    hand_sizes: dict[int, int],
    known_by_seat: dict[int, dict[str, int]],
    target_seat: int,
    card: str,
) -> float:
    """Condition hand-presence probability on exact cards known in hidden hands.

    All guaranteed known cards in non-viewer hands are removed from the
    exchangeable pool. Known target copies make presence certain; otherwise
    sample only the target's remaining unknown slots from the residual pool.
    """
    if target_seat not in hand_sizes:
        raise KeyError(f"Unknown target seat {target_seat}")
    known_total = Counter()
    for counts in known_by_seat.values():
        known_total.update(counts)
    target_known = Counter(known_by_seat.get(target_seat, {}))
    if any(v < 0 for v in unseen_counts.values()):
        raise ValueError("Unseen counts must be non-negative")
    residual = {name: count - known_total[name] for name, count in unseen_counts.items()}
    if any(v < 0 for v in residual.values()):
        raise ValueError("Known hidden cards exceed unseen pool")
    target_size = hand_sizes[target_seat]
    target_known_count = sum(target_known.values())
    if target_known_count > target_size:
        raise ValueError("Known cards exceed target hand size")
    if target_known[card] > 0:
        return 1.0
    unknown_hand_size = target_size - target_known_count
    residual_total = sum(residual.values())
    target_card_count = residual.get(card, 0)
    if unknown_hand_size == 0 or target_card_count == 0 or residual_total == 0:
        return 0.0
    if unknown_hand_size > residual_total:
        raise ValueError("Target unknown hand exceeds residual unknown pool")
    no_card = 1.0
    for i in range(unknown_hand_size):
        no_card *= (residual_total - target_card_count - i) / (residual_total - i)
    return min(1.0, max(0.0, 1.0 - no_card))
