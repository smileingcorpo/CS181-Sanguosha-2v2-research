"""Opt-in delayed-card scoring parameters. Legacy policies stay unchanged.

This is observation-only probability inference with tuned HEURISTIC scores,
not a learned posterior, search, or reinforcement-learning policy.
"""
from dataclasses import dataclass
import math

from .fixed_ablation import ProbabilityFixedAblation
from .physical_agent import PhysicalProbabilityAgent


@dataclass(frozen=True)
class DelayedScoreParams:
    supply_gain: float = 1.65
    indulgence_gain: float = 2.0
    lightning_cost: float = .75
    supply_overflow: bool = False

    def __post_init__(self):
        for value in (self.supply_gain, self.indulgence_gain, self.lightning_cost):
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
                raise ValueError("Delayed scoring values must be finite nonnegative numbers")
        if type(self.supply_overflow) is not bool:
            raise ValueError("supply_overflow must be boolean")


class TunableDelayedScorer(PhysicalProbabilityAgent):
    def __init__(self, score_params=None, **kwargs):
        super().__init__(**kwargs)
        self.score_params = score_params or DelayedScoreParams()

    def base_retention(self, card, obs):
        if card == "lightning":
            return self.score_params.lightning_cost
        return super().card_value(card, obs)

    def card_value(self, card, obs):
        cost = self.base_retention(card, obs)
        if card != "supply_shortage" or not self.score_params.supply_overflow:
            return cost
        me = obs["players"][obs["viewer"]]
        hand = list(me["hand"] or ())
        if card not in hand or len(hand) <= me["hp"]:
            return cost
        def discard_loss(cards):
            excess = max(0, len(cards) - max(0, me["hp"]))
            return sum(sorted(self.base_retention(c, obs) for c in cards)[:excess])
        without = list(hand)
        without.remove(card)
        saving = max(0., discard_loss(hand) - discard_loss(without))
        # Myopic cost approximation: does not predict later draws, damage or use.
        return max(0., cost - saving)

    def score_physical_action(self, obs, action, card_beliefs, physical):
        kind = action["type"]
        if kind in ("use_supply_shortage", "use_indulgence"):
            supply = kind == "use_supply_shortage"
            gain = self.score_params.supply_gain if supply else self.score_params.indulgence_gain
            suit = "club" if supply else "heart"
            target = obs["players"][action["target"]]
            return (self._judgment_failure_probability(physical, suit) *
                    (gain + (4-target["hp"])*.12) - self.card_value(kind[4:], obs))
        return super().score_physical_action(obs, action, card_beliefs, physical)


class TunedProbabilityFixedAgent(ProbabilityFixedAblation):
    def __init__(self, score_params=None, samples=64, seed=1):
        super().__init__(mode="combined", samples=samples, seed=seed)
        self.score_params = score_params or DelayedScoreParams()
        self.scorer = TunableDelayedScorer(self.score_params, samples=samples, seed=seed, joint_aoe=True)
