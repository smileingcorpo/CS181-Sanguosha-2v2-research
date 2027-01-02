"""Strategy-inspired rule variants for the v0.3 card pool; no game simulation."""
from collections import Counter
from math import comb

from sgs2v2.agents.baselines.fixed import FixedRuleAgent, KEEP
from sgs2v2.agents.probability.agent import visible_unseen_counts
from sgs2v2.inference.belief_sampling import map_hidden_hands
from sgs2v2.inference.private_card_knowledge import known_cards_by_seat

RULESETS = {
    "reach": frozenset(("reach",)),
    "tempo": frozenset(("tempo",)),
    "combat": frozenset(("combat",)),
    "reach_combat": frozenset(("reach", "combat")),
    "all": frozenset(("reach", "tempo", "combat")),
}
INFORMATION = ("public", "marginal", "map")
# Deck-blind hand-count heuristics for the public control, not card counting.
GENERIC = {"kill": .23, "dodge": .16, "peach": .075}


class HandModel:
    """A count distribution for one card type across a set of distinct seats."""

    def __init__(self, obs, mode):
        self.mode = mode
        self.viewer = obs["viewer"]
        players = obs["players"]
        self.own = Counter(players[self.viewer]["hand"])
        self.sizes = {p["seat"]: p["hand_count"] for p in players
                      if p["alive"] and p["seat"] != self.viewer}
        self.known = {}
        self.residual = Counter()
        if mode != "public":
            unseen = visible_unseen_counts(obs)
            self.known = {s: Counter(c) for s, c in known_cards_by_seat(obs["log"], self.viewer).items()
                          if s in self.sizes}
            self.residual.update(unseen)
            for counts in self.known.values():
                self.residual.subtract(counts)
            if (any(n < 0 for n in self.residual.values()) or
                    any(sum(c.values()) > self.sizes[s] for s, c in self.known.items()) or
                    sum(self.sizes.values()) + obs["deck_count"] != sum(unseen.values())):
                raise ValueError("Inconsistent observation card counts")
            if mode == "map":
                self.known = {s: Counter(c) for s, c in
                              map_hidden_hands(unseen, self.sizes, self.known).items()}
        self.total = sum(self.residual.values())
        self.cache = {}

    def counts(self, seats, card):
        hidden = tuple(sorted(set(seats) & self.sizes.keys()))
        own = self.own[card] if self.viewer in seats else 0
        key = (hidden, own, card)
        if key not in self.cache:
            exact = own + sum(self.known[s][card] for s in hidden if s in self.known)
            if self.mode == "map":
                result = ((exact, 1.),)
            elif self.mode == "public":
                n = sum(self.sizes[s] for s in hidden)
                p = GENERIC[card]
                result = tuple((i + exact, comb(n, i) * p**i * (1-p)**(n-i)) for i in range(n+1))
            else:
                n = sum(self.sizes[s] - sum(self.known.get(s, {}).values()) for s in hidden)
                k, total = self.residual[card], self.total
                den = comb(total, n)
                result = tuple((i + exact, comb(k, i)*comb(total-k, n-i)/den)
                               for i in range(max(0, n-total+k), min(n, k)+1))
            self.cache[key] = result
        return self.cache[key]

    def none(self, seats, card):
        return sum(p for n, p in self.counts(seats, card) if n == 0)


def distance(players, source, target, remove=None):
    order = [p["seat"] for p in players if p["alive"]]
    delta = abs(order.index(source)-order.index(target))
    base = min(delta, len(order)-delta)
    return max(1, base - equipped(players, source, "offensive_horse", remove)
               + equipped(players, target, "defensive_horse", remove))


def equipped(players, seat, slot, remove=None):
    return (seat, slot) != remove and bool(players[seat]["equipment"][slot])


def can_kill(players, source, target, remove=None):
    return distance(players, source, target, remove) <= 1 + equipped(players, source, "weapon", remove)


def order_after(players, seat):
    return [(seat+i) % 4 for i in range(1, 4) if players[(seat+i) % 4]["alive"]]


class StrategyFixedAgent:
    """Opt-in overlays on the original policy; only engine-supplied legal actions are returned."""

    def __init__(self, variant="all", information="marginal"):
        if variant not in RULESETS or information not in INFORMATION:
            raise ValueError("Unknown rule variant or information mode")
        self.variant, self.information = variant, information
        self.rules = RULESETS[variant]
        self.base = FixedRuleAgent()

    def choose_action(self, obs):
        if obs.get("ruleset") != "v0.3":
            raise ValueError("StrategyFixedAgent requires v0.3")
        fixed = self.base.choose_action(obs)
        legal = obs["legal_actions"]
        if len(legal) == 1:
            return fixed
        if obs["phase"] == "discard" and "tempo" in self.rules:
            return min(legal, key=lambda a: (self.discard_cost(obs, a), a != fixed))
        if obs["phase"] != "play":
            return fixed
        actual = fixed
        kind = fixed["type"]
        own = Counter(obs["players"][obs["viewer"]]["hand"])
        if "reach" in self.rules and kind in ("use_steal", "use_dismantle"):
            options = [a for a in legal if a["type"] in ("use_steal", "use_dismantle")]
            actual = max(options, key=lambda a: (self.control_score(obs, a, own), a == fixed))
        if "tempo" in self.rules and kind in ("use_indulgence", "use_supply_shortage", "use_lightning"):
            options = [a for a in legal if a["type"] in ("use_indulgence", "use_supply_shortage", "use_lightning", "end_play")]
            actual = max(options, key=lambda a: (self.tempo_score(obs, a), a == fixed))
        if "combat" in self.rules and kind in ("use_kill", "use_duel", "end_play", "use_indulgence", "use_supply_shortage", "use_lightning"):
            attacks = [a for a in legal if a["type"] in ("use_kill", "use_duel")]
            if attacks:
                model = HandModel(obs, self.information)
                scores = [self.attack_score(obs, a, model, legal) for a in attacks]
                best = max(range(len(attacks)), key=lambda i: (scores[i], attacks[i] == fixed))
                # Legal Kill is an available default; only veto a clearly bad Duel.
                if scores[best] > 0:
                    return attacks[best]
                if kind == "use_duel":
                    other = [a for a in legal if a["type"] != "use_duel"]
                    return self.base.choose_action({**obs, "legal_actions": other})
        return actual

    @staticmethod
    def control_score(obs, action, own):
        players, seat = obs["players"], obs["viewer"]
        target, choice = action["target"], action["choice"]
        steal = action["type"] == "use_steal"
        enemies = [p["seat"] for p in players if p["alive"] and p["team"] != obs["team"]]
        allies = [p["seat"] for p in players if p["alive"] and p["team"] == obs["team"]]
        hp = players[target]["hp"]
        value = .75 if steal else 0.
        value += .10 * (4-hp)
        if choice == "random_hand":
            n = players[target]["hand_count"]
            return value + .95 + .25*(hp <= 2) + .5/n
        remove = target, choice
        value += .70
        if steal and not players[seat]["equipment"][choice] and not own[choice]:
            value += .24
        # Current action can really remove a reach restriction before this turn ends.
        if not obs["kills_used"] and own["kill"] and not can_kill(players, seat, target) and can_kill(players, seat, target, remove):
            value += 1.0 + .42*(hp <= 2)
        if not steal and own["steal"] and distance(players, seat, target) > 1 and distance(players, seat, target, remove) == 1:
            remaining = players[target]["hand_count"] + sum(bool(e) for e in players[target]["equipment"].values()) - 1
            if remaining:
                value += 1.0
        for friend in allies:
            if friend != seat and not can_kill(players, friend, target) and can_kill(players, friend, target, remove):
                other = any(e != target and can_kill(players, friend, e) for e in enemies)
                value += (.32 if other else .82) + .21*(hp <= 2)
            if can_kill(players, target, friend) and not can_kill(players, target, friend, remove):
                value += .65 + .45*(players[friend]["hp"] <= 2)
        return value

    @staticmethod
    def tempo_score(obs, action):
        kind = action["type"]
        if kind == "end_play":
            return 0.
        players = obs["players"]
        seat = obs["viewer"]
        # Do not use Lightning as an automatic priority when our side is ahead.
        if kind == "use_lightning":
            weighted = [sum((3+p["hp"]) for p in players if p["alive"] and p["team"] == t) for t in (0, 1)]
            return .4 if weighted[obs["team"]] + 2 < weighted[1-obs["team"]] and players[seat]["hp"] > 1 else -.4
        target = action["target"]
        pos = order_after(players, seat).index(target)
        p = players[target]
        already_le = any(c["kind"] == "indulgence" for c in p["judgment_area"])
        if kind == "use_supply_shortage":
            return .9 + .18*(4-min(4,p["hand_count"])) - .1*pos + .16*already_le
        threatened = sum(can_kill(players, target, f["seat"]) * (1.0 + .7*(f["hp"] <= 2))
                         for f in players if f["alive"] and f["team"] == obs["team"])
        return .87 + .22*min(5,p["hand_count"]) + .35*threatened - .20*pos

    @staticmethod
    def discard_cost(obs, action):
        players, seat = obs["players"], obs["viewer"]
        own = Counter(players[seat]["hand"])
        foes = [p["seat"] for p in players if p["alive"] and p["team"] != obs["team"]]
        kept = own - Counter(action["cards"])
        pressure = sum(can_kill(players, f, seat) for f in foes)
        reachable = any(can_kill(players, seat, f) for f in foes)
        steal_reachable = any(distance(players, seat, f) == 1 for f in foes)
        weights = dict(KEEP, lightning=3, steal=8 if steal_reachable else 4,
                       kill=6 if reachable else 4)
        value = sum(weights[c] * n for c,n in kept.items())
        value += (2 + 1.5*pressure) * min(kept["dodge"], max(1,pressure))
        value += 2.0 * min(1,kept["peach"]) + 1.4 * (reachable and kept["kill"] > 0)
        value -= 1.6 * max(0,kept["kill"]-1)
        return -value

    @staticmethod
    def attack_score(obs, action, model, legal):
        players = obs["players"]
        seat, target = obs["viewer"], action["target"]
        enemy, own = players[target], model.own
        order = order_after(players, seat)
        next_ally = order[0] if players[order[0]]["team"] == obs["team"] else None
        follow = next_ally is not None and can_kill(players, next_ally, target)

        def damage_to(dst):
            p = players[dst]
            teammates = tuple(e["seat"] for e in players if e["alive"] and e["team"] == p["team"])
            # At 1 HP, distinguish forcing a Peach from eliminating a player.
            return (2.1 + .33*(4-p["hp"]) +
                    (2.1*model.none(teammates,"peach") if p["hp"] == 1 else 0.))

        if action["type"] == "use_kill":
            miss = 1. - model.none((target,), "dodge")
            # A teammate acting next can turn a forced last Dodge into a hit.
            strip = .80 + (.72 if follow else 0.)
            value = (1-miss)*(damage_to(target) + (.3 if follow else 0.)) + miss*strip - .45
            if own["duel"] and own["kill"] == 1:
                value -= .25
            return value
        can_play_kill = any(a["type"] == "use_kill" for a in legal)
        score = 0.
        for n, prob in model.counts((target,), "kill"):
            mine = own["kill"]
            value = damage_to(target) if mine >= n else -damage_to(seat)
            value += .34 * min(n,mine+1) - .55 * min(n,mine)
            if can_play_kill and mine > 0 and n >= mine:
                value -= .65
            score += prob * value
        return score - .82
