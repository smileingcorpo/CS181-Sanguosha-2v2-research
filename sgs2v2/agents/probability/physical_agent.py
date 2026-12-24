"""v0.3 probability policy with joint physical-card and judgment beliefs.

This preserves the original probability scorer as a baseline. Hidden cards are
sampled from legal observations only; every sample is a consistent allocation
of physical identities to hands, deck and public zones.
"""
from __future__ import annotations

from collections import Counter
from copy import deepcopy
from typing import Any

from .agent import AgentParams, HeuristicAgent, observe_beliefs
from sgs2v2.inference.physical_beliefs import PhysicalBeliefSummary, sample_physical_beliefs


def ordered_aoe_value(obs, response_card, hands, params, response_propensity: float) -> float:
    """One sampled world: follow action order and branch on optional responses.

    Assume a player accepts an available rescue; use their own Peach before a
    teammate's. This is still a heuristic damage score, not an engine rollout.
    """
    players = obs['players']
    viewer = obs['viewer']
    alive = frozenset(p['seat'] for p in players if p['alive'])
    targets = [(viewer + i) % len(players) for i in range(1, len(players))
               if (viewer + i) % len(players) in alive]
    peaches = tuple(hands.get(p['seat'], {}).get('peach', 0) for p in players)

    def follow(index, living, supply):
        if index == len(targets):
            return 0.
        seat = targets[index]
        target = players[seat]
        team = target['team']
        sign = 1. if team != obs['team'] else -1.
        q = response_propensity if hands.get(seat, {}).get(response_card, 0) > 0 else 0.
        blocked = 0.
        if q:
            blocked = q * (sign * params.forced_dodge_value + follow(index + 1, living, supply))
            if q == 1.:
                return blocked
        damage = params.kill_damage + params.low_hp_bonus * (4 - target['hp']) / 4
        if target['hp'] <= 1:
            rescuer = seat if supply[seat] else next((other for other in living
                       if players[other]['team'] == team and supply[other]), None)
            if rescuer is None:
                living = living - {seat}
                damage += params.kill_finish_bonus
                if not any(players[other]['team'] == team for other in living):
                    return blocked + (1. - q) * sign * damage  # Engine ends the effect on a win.
            else:
                supply = supply[:rescuer] + (supply[rescuer] - 1,) + supply[rescuer + 1:]
                damage += .55
        return blocked + (1. - q) * (sign * damage + follow(index + 1, living, supply))

    return follow(0, alive, peaches)


class PhysicalProbabilityAgent(HeuristicAgent):
    """Experimental v0.3 policy using correlated hand and suit/rank posteriors."""

    def __init__(self, params: AgentParams | None = None, samples: int = 128,
                 seed: int = 1, calibrator=None, joint_aoe: bool = False, ordered_aoe: bool = False):
        if type(samples) is not int or samples <= 0:
            raise ValueError('samples must be a positive integer')
        if type(joint_aoe) is not bool or type(ordered_aoe) is not bool:
            raise ValueError('AOE flags must be boolean')
        if ordered_aoe and not joint_aoe:
            raise ValueError('ordered_aoe requires joint_aoe')
        super().__init__(params=params, calibrator=calibrator,
                         inference_mode='history_plus_state')
        self.samples = samples
        self.seed = seed
        self.decisions = 0
        self.joint_aoe = joint_aoe
        self.ordered_aoe = ordered_aoe
        self.last_beliefs: PhysicalBeliefSummary | None = None

    def choose_action(self, obs: dict[str, Any]) -> dict[str, Any]:
        if obs.get('ruleset') != 'v0.3':
            raise ValueError('PhysicalProbabilityAgent requires ruleset v0.3')
        seed = self.seed + self.decisions * 104729
        self.decisions += 1
        self.last_beliefs = sample_physical_beliefs(obs, self.samples, seed)
        card_beliefs = observe_beliefs(obs, self.calibrator, self.inference_mode)
        self.last_card_beliefs = card_beliefs
        actions = obs.get('legal_actions', [])
        if not actions:
            raise ValueError('Agent received no legal actions')
        scored = [(self.score_physical_action(obs, action, card_beliefs, self.last_beliefs), i, action)
                  for i, action in enumerate(actions)]
        return max(scored, key=lambda row: (row[0], -row[1]))[2]

    @staticmethod
    def _judgment_failure_probability(physical: PhysicalBeliefSummary, pass_suit: str) -> float:
        # A postponed judgment neither passes nor skips the current phase.
        top = physical.judgment_top
        return max(0., 1. - top.get('empty', 0.) - top.get(pass_suit, 0.))

    def score_physical_action(self, obs: dict[str, Any], action: dict[str, Any],
                              card_beliefs: dict[int, dict[str, float]],
                              physical: PhysicalBeliefSummary) -> float:
        kind = action['type']
        if kind == 'use_indulgence':
            target = obs['players'][action['target']]
            p_skip = self._judgment_failure_probability(physical, 'heart')
            impact = 2.0 + (4 - target['hp']) * 0.12
            return p_skip * impact - self.card_value('indulgence', obs)
        if kind == 'use_supply_shortage':
            target = obs['players'][action['target']]
            p_skip = self._judgment_failure_probability(physical, 'club')
            impact = 1.65 + (4 - target['hp']) * 0.12
            return p_skip * impact - self.card_value('supply_shortage', obs)
        if kind == 'use_duel':
            target = obs['players'][action['target']]
            p_source_wins = physical.duel_source_win.get(target['seat'], 0.0)
            target_damage = self.params.kill_damage + self.params.low_hp_bonus * (4-target['hp'])/4
            source = obs['players'][obs['viewer']]
            source_damage = self.params.kill_damage + self.params.low_hp_bonus * (4-source['hp'])/4
            return (p_source_wins * target_damage - (1-p_source_wins) * source_damage
                    - self.card_value('duel', obs))
        if kind in ('use_savage_assault', 'use_archery_attack') and self.joint_aoe:
            return self._score_joint_aoe(obs, action, physical)
        if kind == 'use_lightning':
            if physical.judgment_top.get('empty', 0.0) >= 1.0:
                return -self.card_value('lightning', obs)
            return self._lightning_expected_value(obs, physical) - self.card_value('lightning', obs)
        if kind == 'use_kill':
            target = obs['players'][action['target']]
            if target['hp'] <= 1:
                adjusted = deepcopy(card_beliefs)
                own_target_peach = card_beliefs.get(target['seat'], {}).get('peach', 0.0)
                combined = physical.team_rescue.get(target['seat'], own_target_peach)
                ally_seat = next((p['seat'] for p in obs['players']
                                  if p['alive'] and p['team'] == target['team']
                                  and p['seat'] != target['seat']), None)
                if ally_seat is not None:
                    adjusted.setdefault(ally_seat, {})['peach'] = (
                        1.0 if own_target_peach >= 1.0 else
                        max(0.0, min(1.0, (combined - own_target_peach) /
                                     max(1e-12, 1.0 - own_target_peach)))
                    )
                return super().score_action(obs, action, adjusted)
        return super().score_action(obs, action, card_beliefs)

    def _aoe_response_propensity(self) -> float:
        return .92

    def _score_joint_aoe(self, obs: dict[str, Any], action: dict[str, Any],
                         physical: PhysicalBeliefSummary) -> float:
        """Score all AOE targets within each shared posterior hand sample.

        This keeps each target's response card and its team's rescue Peaches in
        the same world instead of combining independent marginal probabilities.
        The 0.92 response propensity matches the original probability scorer.
        """
        kind = action['type']
        response_card = 'kill' if kind == 'use_savage_assault' else 'dodge'
        viewer = obs['viewer']
        own_hand = Counter(obs['players'][viewer]['hand'] or ())
        targets = [p for p in obs['players'] if p['alive'] and p['seat'] != viewer]
        if not physical.hand_samples:
            return super().score_action(obs, action)

        if self.ordered_aoe:
            total = sum(ordered_aoe_value(obs, response_card, {**sample, viewer: own_hand},
                                          self.params, self._aoe_response_propensity())
                        for sample in physical.hand_samples)
            return total / len(physical.hand_samples) - self.card_value(kind[4:], obs)

        total = 0.0
        for sampled_hands in physical.hand_samples:
            world_value = 0.0
            for target in targets:
                seat = target['seat']
                hand = sampled_hands.get(seat, {})
                has_response = hand.get(response_card, 0) > 0
                response_probability = 0.92 if has_response else 0.0
                sign = 1.0 if target['team'] != obs['team'] else -1.0
                damage_value = (self.params.kill_damage +
                                self.params.low_hp_bonus * (4-target['hp'])/4)
                unblocked_value = damage_value
                if target['hp'] <= 1:
                    can_rescue = any(
                        player['alive'] and player['team'] == target['team'] and
                        (own_hand['peach'] > 0 if player['seat'] == viewer else
                         sampled_hands.get(player['seat'], {}).get('peach', 0) > 0)
                        for player in obs['players']
                    )
                    unblocked_value += 0.55 if can_rescue else self.params.kill_finish_bonus
                world_value += sign * (
                    response_probability * self.params.forced_dodge_value +
                    (1-response_probability) * unblocked_value
                )
            total += world_value
        return (total / len(physical.hand_samples) -
                self.card_value(kind[4:], obs))

    def _lightning_expected_value(self, obs: dict[str, Any],
                                  physical: PhysicalBeliefSummary) -> float:
        """Approximate team utility over repeated transfers using current hit odds.

        Future turns draw other cards before some later judgments, so reusing the
        current hit probability is an explicit stationary-hazard approximation,
        not an exact long-horizon forecast.
        """
        p_hit = physical.judgment_top.get('lightning_hit', 0.0)
        if p_hit <= 0.0:
            return 0.0
        alive = [p['seat'] for p in obs['players'] if p['alive']]
        if len(alive) <= 1:
            return 0.0
        viewer = obs['viewer']
        if viewer not in alive:
            return 0.0
        start = alive.index(viewer)
        route = alive[start:] + alive[:start]
        team = obs['team']
        probability_reaches = 1.0
        expected = 0.0
        for attempt in range(1024):
            seat = route[attempt % len(route)]
            player = obs['players'][seat]
            sign = 1.0 if player['team'] != team else -1.0
            hp = player['hp']
            damage_value = 2.0 * min(3, max(0, hp))
            if hp <= 3:
                damage_value += 3.0
            expected += probability_reaches * p_hit * sign * damage_value
            probability_reaches *= 1.0 - p_hit
            if probability_reaches < 1e-8:
                break
        return expected
