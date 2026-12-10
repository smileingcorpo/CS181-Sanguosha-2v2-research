"""Small, explicit utility layer: possession is not the same as response."""
from __future__ import annotations


def response_probability(p_has_card: float, p_uses_if_holding: float) -> float:
    """P(response) under a simple conditional-use assumption.

    This product is only appropriate when ``p_uses_if_holding`` is calibrated
    for the same card, situation, and opponent policy. It keeps card possession
    inference separate from behavior inference.
    """
    for name, value in (("p_has_card", p_has_card), ("p_uses_if_holding", p_uses_if_holding)):
        if not 0.0 <= value <= 1.0:
            raise ValueError(f"{name} must be in [0, 1]")
    return p_has_card * p_uses_if_holding


def expected_action_value(p_response: float, value_if_response: float,
                          value_if_no_response: float) -> float:
    """Expected value of one binary-response action, in caller's utility units."""
    if not 0.0 <= p_response <= 1.0:
        raise ValueError("p_response must be in [0, 1]")
    return p_response * value_if_response + (1.0-p_response) * value_if_no_response


def rank_binary_response_actions(actions: list[dict], response_probabilities: dict[str, float]) -> list[dict]:
    """Score explicitly parameterized candidates and return descending order.

    Each candidate has ``id``, ``value_if_response`` and ``value_if_no_response``.
    This is a transparent baseline, not a learned policy or game-theoretic value.
    """
    ranked = []
    for action in actions:
        key = action["id"]
        p = response_probabilities[key]
        score = expected_action_value(p, action["value_if_response"], action["value_if_no_response"])
        ranked.append({**action, "p_response": p, "expected_value": score})
    return sorted(ranked, key=lambda row: (-row["expected_value"], row["id"]))
