"""Fixed priorities using own hand and public HP only: no belief or search.

This deliberately transparent reference differs from the probabilistic scorer.
Use the separate deck-prior scorer control to isolate inference information.
"""
from collections import Counter

KEEP = {"kill": 6, "dodge": 8, "peach": 10, "draw2": 9, "dismantle": 7,
        "steal": 8, "weapon": 3, "offensive_horse": 3, "defensive_horse": 4,
        "duel": 5, "savage_assault": 5, "archery_attack": 5,
        "god_salvation": 4, "amazing_grace": 2,
        "indulgence": 5, "supply_shortage": 5, "lightning": 6}
PRIORITY = ("use_peach", "use_draw2", "equip", "use_steal", "use_dismantle",
            "use_savage_assault", "use_archery_attack", "use_kill", "use_duel",
            "use_indulgence", "use_supply_shortage", "use_lightning",
            "use_god_salvation", "use_amazing_grace", "end_play")


class FixedRuleAgent:
    def choose_action(self, obs):
        actions = obs.get("legal_actions", [])
        if not actions:
            raise ValueError("No legal actions")
        viewer = obs["viewer"]
        me = obs["players"][viewer]
        hand = Counter(me["hand"] or ())
        for response in ("play_rescue_peach", "play_dodge", "play_response_kill"):
            found = next((a for a in actions if a["type"] == response), None)
            if found is not None:
                return found
        if obs["phase"] in ("respond_dodge", "respond_kill", "dying_self", "dying_ally"):
            return next(a for a in actions if a["type"] == "pass")
        if obs["phase"] == "discard":
            return min(actions, key=lambda a: (sum(KEEP[c] for c in a["cards"]), tuple(a["cards"])))
        if obs["phase"] == "choose_grace":
            return max(actions, key=lambda a: KEEP[a["card"]])
        if "judgment" in obs["phase"]:
            raise ValueError("Judgment must be resolved automatically by the engine")
        for kind in PRIORITY:
            choices = [a for a in actions if a["type"] == kind]
            if kind == "equip":
                choices = [a for a in choices if not me["equipment"][a["slot"]]]
            if kind == "use_duel" and not hand["kill"]:
                choices = []
            if kind in ("use_indulgence", "use_supply_shortage"):
                choices = [a for a in choices if a["target"] != viewer]
            if kind == "use_lightning":
                choices = [a for a in choices if not any(
                    card.get("kind") == "lightning"
                    for card in me.get("judgment_area", []))]
            if kind in ("use_savage_assault", "use_archery_attack"):
                impact = sum((1 if p["team"] != me["team"] else -1) * (5-p["hp"])
                             for p in obs["players"] if p["alive"] and p["seat"] != viewer)
                ally_critical = any(p["alive"] and p["team"] == me["team"] and
                                    p["seat"] != viewer and p["hp"] <= 1 for p in obs["players"])
                if impact <= 0 or ally_critical:
                    choices = []
            if kind == "use_god_salvation":
                net = sum((1 if p["team"] == me["team"] else -1)
                          for p in obs["players"] if p["alive"] and p["hp"] < 4)
                if net <= 0:
                    choices = []
            if kind == "use_amazing_grace":
                net = sum(1 if p["team"] == me["team"] else -1 for p in obs["players"] if p["alive"])
                if net <= 0:
                    choices = []
            if choices:
                return min(choices, key=lambda a: (obs["players"][a["target"]]["hp"]
                           if "target" in a else 0, a.get("target", -1),
                           {"weapon":0,"defensive_horse":1,"offensive_horse":2,"random_hand":3}.get(a.get("choice"), 4)))
        raise ValueError(f"Unsupported decision phase/actions: {obs['phase']}, {actions}")
