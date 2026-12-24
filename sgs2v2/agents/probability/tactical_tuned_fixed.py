"""Opt-in tactical heuristic weights; defaults reproduce the legacy scorer.

Response propensity is conditional on holding a response, not a hand posterior.
Fixed eligibility/priority and the existing rescue-cost formula are preserved.
"""
from collections import Counter
from dataclasses import dataclass
import math

from .agent import AgentParams
from .fixed_ablation import ProbabilityFixedAblation
from .tuned_fixed import DelayedScoreParams, TunableDelayedScorer


@dataclass(frozen=True)
class TacticalScoreParams:
    kill_damage: float = 2.
    low_hp_bonus: float = 2.8
    kill_finish_bonus: float = 3.
    forced_dodge_value: float = .95
    aoe_cost: float = 1.2
    duel_cost: float = 1.
    delayed_low_hp: float = .12
    response_propensity: float = .92
    duel_self_risk: float = 1.

    def __post_init__(self):
        for value in vars(self).values():
            if (isinstance(value, bool) or not isinstance(value, (int, float))
                    or not math.isfinite(value) or value < 0):
                raise ValueError("Weights must be finite nonnegative numbers")
        if self.response_propensity > 1:
            raise ValueError("Conditional response probability must not exceed one")


class TacticalTunableScorer(TunableDelayedScorer):
    def __init__(self, delayed_params=None, tactical_params=None, **kwargs):
        self.tactical_params = tactical_params or TacticalScoreParams()
        t = self.tactical_params
        params = AgentParams(kill_damage=t.kill_damage, low_hp_bonus=t.low_hp_bonus,
                            kill_finish_bonus=t.kill_finish_bonus,
                            forced_dodge_value=t.forced_dodge_value)
        super().__init__(score_params=delayed_params, params=params, **kwargs)

    def base_retention(self, card, obs):
        if card in ("savage_assault", "archery_attack"):
            return self.tactical_params.aoe_cost
        if card == "duel":
            return self.tactical_params.duel_cost
        return super().base_retention(card, obs)

    def score_physical_action(self, obs, action, card_beliefs, physical):
        score = super().score_physical_action(obs, action, card_beliefs, physical)
        t = self.tactical_params
        kind = action["type"]
        if kind in ("use_indulgence", "use_supply_shortage"):
            suit = "heart" if kind == "use_indulgence" else "club"
            hp = obs["players"][action["target"]]["hp"]
            score += (1.-physical.judgment_top.get(suit, 0.)) * (4-hp) * (t.delayed_low_hp-.12)
        elif kind == "use_duel":
            hp = obs["players"][obs["viewer"]]["hp"]
            p_win = physical.duel_source_win.get(action["target"], 0.)
            source_damage = t.kill_damage + t.low_hp_bonus*(4-hp)/4
            score -= (t.duel_self_risk-1.) * (1.-p_win) * source_damage
        elif kind == "use_kill" and t.response_propensity != .92:
            target = obs["players"][action["target"]]
            beliefs = card_beliefs.get(target["seat"], {})
            damage = t.kill_damage + t.low_hp_bonus*(4-target["hp"])/4
            finish = 0.
            if target["hp"] <= 1:
                own_peach = beliefs.get("peach", 0.)
                rescue = own_peach
                ally = next((p for p in obs["players"] if p["alive"] and
                             p["team"] == target["team"] and p["seat"] != target["seat"]), None)
                if ally is not None:
                    joint = physical.team_rescue.get(target["seat"], own_peach)
                    ally_peach = (1. if own_peach >= 1. else
                                  max(0., min(1., (joint-own_peach)/max(1e-12, 1.-own_peach))))
                    rescue = 1.-(1.-own_peach)*(1.-ally_peach)
                finish = t.kill_finish_bonus*(1.-rescue)
            # Exact delta to the original kill formula: no other term changes.
            score += (t.response_propensity-.92) * beliefs.get("dodge", 0.) * (
                t.forced_dodge_value-damage-finish)
        return score

    def _aoe_response_propensity(self) -> float:
        return self.tactical_params.response_propensity

    def _score_joint_aoe(self, obs, action, physical):
        if self.ordered_aoe or not physical.hand_samples or self.tactical_params.response_propensity == .92:
            return super()._score_joint_aoe(obs, action, physical)
        # Keep the same sample-wise response/rescue dependencies as the legacy scorer.
        response_card = "kill" if action["type"] == "use_savage_assault" else "dodge"
        viewer, t = obs["viewer"], self.tactical_params
        own_hand = Counter(obs["players"][viewer]["hand"] or ())
        targets = [p for p in obs["players"] if p["alive"] and p["seat"] != viewer]
        total = 0.
        for sampled in physical.hand_samples:
            for target in targets:
                q = t.response_propensity if sampled.get(target["seat"], {}).get(response_card, 0) > 0 else 0.
                value = t.kill_damage + t.low_hp_bonus*(4-target["hp"])/4
                if target["hp"] <= 1:
                    rescue = any(p["alive"] and p["team"] == target["team"] and
                        (own_hand["peach"] > 0 if p["seat"] == viewer else
                         sampled.get(p["seat"], {}).get("peach", 0) > 0) for p in obs["players"])
                    value += .55 if rescue else t.kill_finish_bonus
                sign = 1. if target["team"] != obs["team"] else -1.
                total += sign*(q*t.forced_dodge_value + (1.-q)*value)
        return total/len(physical.hand_samples) - self.card_value(action["type"][4:], obs)


class TacticalTunedFixedAgent(ProbabilityFixedAblation):
    def __init__(self, delayed_params=None, tactical_params=None, samples=64, seed=1, ordered_aoe=False):
        super().__init__(mode="combined", samples=samples, seed=seed)
        self.delayed_params = delayed_params or DelayedScoreParams()
        self.tactical_params = tactical_params or TacticalScoreParams()
        self.scorer = TacticalTunableScorer(self.delayed_params, self.tactical_params,
                                           samples=samples, seed=seed, joint_aoe=True, ordered_aoe=ordered_aoe)
