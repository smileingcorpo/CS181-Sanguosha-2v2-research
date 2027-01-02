"""Further opt-in rules: value removal by the opening it creates, or hold Kill."""
from collections import Counter

from .strategy_fixed import HandModel, StrategyFixedAgent, order_after


class SetupStrategyAgent(StrategyFixedAgent):
    def __init__(self, variant="setup", information="marginal"):
        if variant not in ("setup", "patient", "combined"):
            raise ValueError("Unknown setup variant")
        super().__init__("all", information)
        self.setup = variant in ("setup", "combined")
        self.patient = variant in ("patient", "combined")

    def choose_action(self, obs):
        fixed = super().choose_action(obs)
        if obs["phase"] != "play" or len(obs["legal_actions"]) == 1:
            return fixed
        if self.setup and fixed["type"] in ("use_dismantle", "use_steal"):
            attacks = tuple(a["target"] for a in obs["legal_actions"] if a["type"] == "use_kill")
            removals = [a for a in obs["legal_actions"] if a["type"] in ("use_dismantle", "use_steal")]
            if attacks and any(a["choice"] == "random_hand" for a in removals):
                model = HandModel(obs, self.information)
                return max(removals, key=lambda a: (self.control_score(obs, a, model.own)
                             + self.opening_bonus(obs, a, attacks, model), a == fixed))
        if self.patient and fixed["type"] == "use_kill":
            viewer = obs["viewer"]
            players = obs["players"]
            me = players[viewer]
            after = order_after(players, viewer)
            if (me["hand_count"] <= me["hp"] and Counter(me["hand"])["kill"] == 1
                    and players[after[0]]["team"] != obs["team"]):
                model = HandModel(obs, self.information)
                if all(model.none((a["target"],), "dodge") < .15
                       for a in obs["legal_actions"] if a["type"] == "use_kill"):
                    return super().choose_action({**obs, "legal_actions": [
                        a for a in obs["legal_actions"] if a["type"] != "use_kill"]})
        return fixed

    @staticmethod
    def only_copy_at(model, card, team, seat):
        """P(team has exactly one, held by seat); all team members are hidden."""
        p_one = sum(p for n, p in model.counts(team, card) if n == 1)
        known = {s: model.known.get(s, {}).get(card, 0) for s in team}
        if any(known.values()):
            return p_one if known[seat] else 0.
        slots = {s: model.sizes[s] - sum(model.known.get(s, {}).values()) for s in team}
        return p_one * slots[seat] / max(1, sum(slots.values()))

    @classmethod
    def opening_bonus(cls, obs, action, attack_targets, model):
        if action["choice"] != "random_hand":
            return 0.
        players = obs["players"]
        target = action["target"]
        player = players[target]
        team = tuple(p["seat"] for p in players if p["alive"] and p["team"] == player["team"])
        # Exactly one Dodge matters for the imminent Kill, not simply any Dodge.
        after_dodge = sum(p for n, p in model.counts((target,), "dodge") if n == 1)
        hit_value = 2.4 + .65 * (player["hp"] <= 2)
        dodge = hit_value * after_dodge if target in attack_targets else 0.
        # Approximate miss and rescue as separate events; actual removal is random.
        unblocked_lethal = max((model.none((s,), "dodge") for s in attack_targets
                               if s in team and players[s]["hp"] == 1), default=0.)
        peach = 2.6 * unblocked_lethal * cls.only_copy_at(model, "peach", team, target)
        return max(dodge, peach) / player["hand_count"]
