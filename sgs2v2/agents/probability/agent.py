"""Information-safe, rule-based policy for the simplified 2v2 Sanguosha engine."""
from __future__ import annotations
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from sgs2v2.engine import CARD_COUNTS
from sgs2v2.inference.private_card_knowledge import known_cards_by_seat
from sgs2v2.inference.probability_inference import estimate_hand_beliefs_with_knowledge, load_calibrator, probability_at_least_one

CARD_TYPES = tuple(CARD_COUNTS)

@dataclass(frozen=True)
class AgentParams:
    kill_damage: float = 2.0
    low_hp_bonus: float = 2.8
    kill_finish_bonus: float = 3.0
    dodge_damage: float = 2.7
    forced_dodge_value: float = 0.95
    peach_heal: float = 1.7
    peach_critical_bonus: float = 2.4
    draw_card_value: float = 1.45
    draw2_bonus: float = 0.4
    hand_disruption: float = 0.85
    threat_target_bonus: float = 0.0
    steal_gain: float = 1.0
    equip_weapon: float = 1.3
    equip_offhorse: float = 1.0
    equip_defhorse: float = 1.1
    conserve_dodge: float = 0.35
    risk_aversion: float = 1.0


def _distance(obs: dict[str, Any], source: int, target: int) -> int:
    players = obs["players"]
    living = [p["seat"] for p in players if p["alive"]]
    if len(living) <= 2:
        base = 1
    else:
        i, j = living.index(source), living.index(target)
        n = len(living)
        base = min((j-i) % n, (i-j) % n)
    src_eq, dst_eq = players[source]["equipment"], players[target]["equipment"]
    return max(1, base - int(src_eq["offensive_horse"] is not None)
               + int(dst_eq["defensive_horse"] is not None))


def visible_unseen_counts(obs: dict[str, Any]) -> dict[str, int]:
    """Reconstruct the viewer's unseen pool only from their observation."""
    viewer = obs["viewer"]
    own = next(p for p in obs["players"] if p["seat"] == viewer)
    known = Counter(own["hand"] or [])
    known.update(obs["discard_pile"])
    for p in obs["players"]:
        known.update(card for card in p["equipment"].values() if card)
    if "judgment_areas" in obs:
        for area in obs["judgment_areas"].values():
            known.update(info["kind"] for info in area)
    else:
        for p in obs["players"]:
            known.update(info["kind"] for info in p.get("judgment_area", ()))
    if "resolving" in obs:
        known.update(obs["resolving"])
    elif obs["phase"] in ("respond_dodge", "dying_self", "dying_ally"):
        known["kill"] += 1  # Legacy serialized observations.
    known.update(obs.get("public_pool", ()))
    composition = obs.get("card_counts", CARD_COUNTS)
    counts = {c: composition[c] - known[c] for c in composition}
    if any(n < 0 for n in counts.values()):
        raise ValueError(f"Visible card accounting exceeds deck composition: {counts}")
    return counts


def observe_beliefs(obs: dict[str, Any], calibrator: dict[str, Any] | None = None,
                    mode: str = "history_plus_state") -> dict[int, dict[str, float]]:
    """Infer hidden hands using progressively richer legal evidence.

    ``deck_prior`` uses only deck composition and hidden hand sizes.
    ``state_only`` additionally conditions on currently visible card depletion.
    ``history_plus_state`` also conditions on exact card identities retained
    from the acting player's visible history. ``prior_only`` and ``full`` are
    backward-compatible aliases.
    """
    aliases = {"prior_only": "deck_prior", "full": "history_plus_state"}
    mode = aliases.get(mode, mode)
    if mode not in ("deck_prior", "state_only", "history_plus_state"):
        raise ValueError("mode must be 'deck_prior', 'state_only', or 'history_plus_state'")
    composition = obs.get("card_counts", CARD_COUNTS)
    card_types = tuple(composition)
    viewer = obs["viewer"]
    hand_sizes = {p["seat"]: p["hand_count"] for p in obs["players"]
                  if p["alive"] and p["seat"] != viewer}
    if mode == "deck_prior":
        total = sum(composition.values())
        return {seat: {card: probability_at_least_one(
                    total, composition[card], hand_size)
                for card in card_types}
                for seat, hand_size in hand_sizes.items()}
    unseen = visible_unseen_counts(obs)
    if mode == "state_only":
        total = sum(unseen.values())
        return {seat: {card: probability_at_least_one(
                    total, unseen[card], hand_size)
                for card in card_types}
                for seat, hand_size in hand_sizes.items()}
    known = known_cards_by_seat(obs.get("log", []), viewer)
    return estimate_hand_beliefs_with_knowledge(
        unseen, hand_sizes, known, tuple(hand_sizes),
        card_types=card_types, calibrator=calibrator)


class HeuristicAgent:
    def __init__(self, params: AgentParams | None = None,
                 calibrator: dict[str, Any] | str | Path | None = None,
                 inference_mode: str = "history_plus_state"):
        aliases = {"prior_only": "deck_prior", "full": "history_plus_state"}
        inference_mode = aliases.get(inference_mode, inference_mode)
        if inference_mode not in ("deck_prior", "state_only", "history_plus_state"):
            raise ValueError("inference_mode must be 'deck_prior', 'state_only', or 'history_plus_state'")
        self.params = params or AgentParams()
        self.calibrator = load_calibrator(calibrator) if isinstance(calibrator, (str, Path)) else calibrator
        self.inference_mode = inference_mode

    def choose_action(self, obs: dict[str, Any]) -> dict[str, Any]:
        actions = obs.get("legal_actions", [])
        if not actions:
            raise ValueError("Agent received no legal actions")
        beliefs = observe_beliefs(obs, self.calibrator, self.inference_mode)
        scored = [(self.score_action(obs, action, beliefs), i, action)
                  for i, action in enumerate(actions)]
        # Stable tie-breaking makes evaluation reproducible and avoids hidden-state RNG.
        return max(scored, key=lambda row: (row[0], -row[1]))[2]

    def _kill_response_propensity(self) -> float:
        return .92

    def score_action(self, obs: dict[str, Any], action: dict[str, Any],
                     beliefs: dict[int, dict[str, float]] | None = None) -> float:
        p = self.params
        if beliefs is None:
            beliefs = observe_beliefs(obs, self.calibrator, self.inference_mode)
        viewer, phase = obs["viewer"], obs["phase"]
        me = obs["players"][viewer]
        hp = me["hp"]
        own_hand = Counter(me["hand"] or [])
        kind = action["type"]

        if kind == "pass":
            if phase in ("respond_dodge", "respond_kill"):
                return 0.0
            # Passing a dying/rescue opportunity means teammate death or self death.
            return -100.0
        if kind == "play_dodge":
            return p.dodge_damage * (1 + p.risk_aversion * (4-hp)/4) - p.conserve_dodge * (hp >= 3) - self.card_value("dodge", obs)
        if kind == "play_response_kill":
            return p.dodge_damage * (1 + p.risk_aversion * (4-hp)/4) - self.card_value("kill", obs)
        if kind == "choose_grace":
            return self.card_value(action["card"], obs)
        if kind == "use_god_salvation":
            gain = sum((1 if x["team"] == me["team"] else -1) *
                       (p.peach_heal + p.peach_critical_bonus*(4-x["hp"])/4)
                       for x in obs["players"] if x["alive"] and x["hp"] < 4)
            return gain - self.card_value("god_salvation", obs)
        if kind == "use_amazing_grace":
            # Everyone gets one public card, but the user has first choice.
            count = sum((1 if x["team"] == me["team"] else -1) for x in obs["players"] if x["alive"])
            return p.draw_card_value * count + .4 - self.card_value("amazing_grace", obs)
        if kind in ("use_indulgence", "use_supply_shortage"):
            target = obs["players"][action["target"]]
            area = target.get("judgment_area", [])
            if any(item.get("kind") == kind[4:] for item in area):
                return -10.0
            delayed_value = 2.0 if kind == "use_indulgence" else 1.65
            pressure = (4 - target["hp"]) * 0.12
            return delayed_value + pressure - self.card_value(kind[4:], obs)
        if kind == "use_lightning":
            if any(item.get("kind") == "lightning" for item in me.get("judgment_area", [])):
                return -10.0
            # It is a risky self-targeted delayed tactic, so use only when healthy.
            return (0.35 if hp == 4 else -0.5) - self.card_value("lightning", obs)
        if kind in ("use_duel", "use_savage_assault", "use_archery_attack"):
            card = kind[4:]
            required = "dodge" if card == "archery_attack" else "kill"
            targets = [obs["players"][action["target"]]] if card == "duel" else [
                x for x in obs["players"] if x["alive"] and x["seat"] != viewer]
            gain = 0.
            for target in targets:
                response = beliefs.get(target["seat"], {}).get(required, 0.) * .92
                damage = p.kill_damage + p.low_hp_bonus*(4-target["hp"])/4
                if card == "duel" and own_hand["kill"] == 0:
                    # A single enemy response makes the user lose this duel.
                    gain += (1-response)*damage - response*(p.kill_damage+p.low_hp_bonus*(4-hp)/4)
                else:
                    gain += (1 if target["team"] != me["team"] else -1) * (
                        (1-response)*damage + response*p.forced_dodge_value)
            return gain - self.card_value(card, obs)
        if kind == "play_rescue_peach":
            victim = obs["pending"]["victim"]
            return 100.0 + (4-obs["players"][victim]["hp"])
        if kind == "discard":
            values = [self.card_value(c, obs) for c in action["cards"]]
            return -sum(values)
        if kind == "end_play":
            return 0.0
        if kind == "use_peach":
            return p.peach_heal + p.peach_critical_bonus * (4-hp)/4 - self.card_value("peach", obs)
        if kind == "use_draw2":
            return 2*p.draw_card_value + p.draw2_bonus - self.card_value("draw2", obs)
        if kind == "use_kill":
            target = obs["players"][action["target"]]
            target_b = beliefs.get(action["target"], {})
            dodge = target_b.get("dodge", 0.0)
            # A response is likely when a Dodge is held; reserve some chance of conserving it.
            p_dodge_response = dodge * self._kill_response_propensity()
            damage_value = p.kill_damage + p.low_hp_bonus * (4-target["hp"])/4
            finish = 0.0
            rescue_cost = 0.0
            if target["hp"] <= 1:
                ally = next((x for x in obs["players"] if x["alive"] and x["team"] == target["team"]
                             and x["seat"] != target["seat"]), None)
                p_self_peach = target_b.get("peach", 0.0)
                p_ally_peach = beliefs.get(ally["seat"], {}).get("peach", 0.0) if ally else 0.0
                p_rescue = 1-(1-p_self_peach)*(1-p_ally_peach)
                finish = p.kill_finish_bonus * (1-p_rescue)
                # Forcing either side to spend a Peach is useful even if the target survives.
                rescue_cost = 0.55*p_rescue
            # A blocked attack still trades the attacker's Kill for the target's Dodge.
            return ((1-p_dodge_response)*(damage_value+finish+rescue_cost)
                    + p_dodge_response*p.forced_dodge_value - self.card_value("kill", obs))
        if kind in ("use_dismantle", "use_steal"):
            target_seat = action["target"]
            target = obs["players"][target_seat]
            choice = action["choice"]
            if choice == "random_hand":
                expected = self.expected_hand_card_value(beliefs.get(target_seat, {}), obs, target_seat)
                denial = p.hand_disruption * (1 + max(0, 2-target["hp"])*0.25)
                if p.threat_target_bonus:
                    denial += p.threat_target_bonus*self.target_hand_threat_bonus(target_seat, beliefs, obs)
                gain = p.steal_gain if kind == "use_steal" else 0.0
                return expected * (0.85 if kind == "use_dismantle" else 1.0) + denial + gain - self.card_value("steal" if kind == "use_steal" else "dismantle", obs)
            slot = choice
            gear = target["equipment"][slot]
            slot_value = {"weapon": 1.35, "offensive_horse": 1.0, "defensive_horse": 1.1}.get(slot, 0.5)
            if slot == "weapon":
                slot_value += 0.9 * (target["hp"] <= 2)
            gain = 0.6 if kind == "use_steal" else 0.0
            return slot_value + gain - self.card_value("steal" if kind == "use_steal" else "dismantle", obs)
        if kind == "equip":
            slot = action["slot"]
            current = me["equipment"][slot]
            base = {"weapon": p.equip_weapon, "offensive_horse": p.equip_offhorse,
                    "defensive_horse": p.equip_defhorse}[slot]
            if current:
                # Replacing identical gear is never strategically valuable in this ruleset.
                return -0.2
            if slot == "weapon":
                reachable_before = self.reachable_enemy_count(obs, viewer, with_weapon=False)
                reachable_after = self.reachable_enemy_count(obs, viewer, with_weapon=True)
                base += 1.5 * (reachable_after-reachable_before)
            elif slot == "offensive_horse":
                base += 0.7 * sum(_distance(obs, viewer, e["seat"]) == 2
                    for e in obs["players"] if e["alive"] and e["team"] != me["team"])
            elif slot == "defensive_horse":
                base += 0.6 * sum(_distance(obs, e["seat"], viewer) == 1
                    for e in obs["players"] if e["alive"] and e["team"] != me["team"])
            return base - self.card_value(action["card"], obs)
        return -10.0

    def target_hand_threat_bonus(self, seat: int, beliefs: dict[int, dict[str, float]],
                                 obs: dict[str, Any]) -> float:
        """Prefer disrupting unusually threatening hands using calibrated all-card beliefs."""
        hand_size=obs["players"][seat]["hand_count"]
        if hand_size<=0 or self.inference_mode == "deck_prior":return 0.0
        unseen=visible_unseen_counts(obs);total=sum(unseen.values())
        if total<=0:return 0.0
        weights={"kill":0.7,"dodge":0.15,"peach":0.45,"draw2":0.8,
                 "dismantle":0.3,"steal":0.55,"weapon":0.25,
                 "offensive_horse":0.2,"defensive_horse":0.2}
        belief=beliefs.get(seat,{})
        excess=0.0
        for card,weight in weights.items():
            prior=probability_at_least_one(total,unseen[card],hand_size)
            excess+=weight*(belief.get(card,prior)-prior)
        return max(0.0,excess)

    @staticmethod
    def reachable_enemy_count(obs: dict[str, Any], seat: int, with_weapon: bool) -> int:
        me = obs["players"][seat]
        weapon = bool(me["equipment"]["weapon"]) or with_weapon
        reach = 2 if weapon else 1
        return sum(1 for e in obs["players"] if e["alive"] and e["team"] != me["team"]
                   and _distance(obs, seat, e["seat"]) <= reach)

    def card_value(self, card: str, obs: dict[str, Any]) -> float:
        p = self.params
        me = obs["players"][obs["viewer"]]
        hp = me["hp"]
        values = {"kill": 0.8, "dodge": 1.1, "peach": 1.15 + 0.4*(4-hp)/4,
                  "draw2": 1.9, "dismantle": 1.45, "steal": 1.6,
                  "weapon": 1.15, "offensive_horse": 0.9, "defensive_horse": 1.0,
                  "duel": 1.0, "savage_assault": 1.2, "archery_attack": 1.2,
                  "god_salvation": 1.0, "amazing_grace": 0.8,
                  "indulgence": 1.35, "supply_shortage": 1.25, "lightning": 0.75}
        if card == "kill" and obs["kills_used"] == 0:
            enemies = [e for e in obs["players"] if e["alive"] and e["team"] != me["team"]]
            if any(_distance(obs, me["seat"], e["seat"]) <= (2 if me["equipment"]["weapon"] else 1) for e in enemies):
                values[card] += 0.2
        return values.get(card, 0.5)

    def expected_hand_card_value(self, beliefs: dict[str, float], obs: dict[str, Any],
                                 target_seat: int | None = None) -> float:
        """Expected utility of one random hand card, conditioning on known identities."""
        if target_seat is None:
            return 1.0
        composition = obs.get("card_counts", CARD_COUNTS)
        card_types = tuple(composition)
        viewer = obs["viewer"]
        known = known_cards_by_seat(obs.get("log", []), viewer)
        exact = Counter(known.get(target_seat, {}))
        player = obs["players"][target_seat]
        slots = player["hand_count"] - sum(exact.values())
        if player["hand_count"] <= 0:
            return 0.0
        if self.inference_mode == "deck_prior":
            total = sum(composition.values())
            return sum(composition[c] * self.card_value(c, obs)
                       for c in card_types) / total
        unseen = visible_unseen_counts(obs)
        if self.inference_mode == "state_only":
            total = sum(unseen.values())
            return (sum(unseen[c] * self.card_value(c, obs) for c in card_types) / total
                    if total else 0.0)
        all_known = Counter()
        for held in known.values():
            all_known.update(held)
        residual = {c: unseen[c]-all_known[c] for c in card_types}
        if any(n < 0 for n in residual.values()):
            return 1.0
        residual_total = sum(residual.values())
        utility = sum(n*self.card_value(c, obs) for c,n in exact.items())
        if slots > 0 and residual_total > 0:
            utility += slots * sum(residual[c]*self.card_value(c, obs) for c in card_types)/residual_total
        return utility/player["hand_count"]
