"""Minimal simulator for the custom simplified 2v2 Sanguosha rules v0.1.

This is an environment prototype, not an AI. Hidden information is exposed only
through observe(player); full_state() is intended for tests/debugging only.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from copy import deepcopy
import random
from typing import Any


CARD_COUNTS = {
    "kill": 24,
    "dodge": 12,
    "peach": 8,
    "draw2": 4,
    "dismantle": 4,
    "steal": 4,
    "weapon": 4,
    "offensive_horse": 2,
    "defensive_horse": 2,
}
PLAY, DISCARD, DODGE, DYING_SELF, DYING_ALLY = (
    "play", "discard", "respond_dodge", "dying_self", "dying_ally"
)


class IllegalAction(ValueError):
    """Raised when an action is not legal in the current decision state."""


def card_kind(card: Any) -> str:
    """Return the rules-level kind for legacy strings or physical card objects."""
    return getattr(card, "kind", card)


def card_kind_counts(cards) -> Counter:
    return Counter(card_kind(card) for card in cards)


EXPANDED_CARD_COUNTS = {**CARD_COUNTS, "duel": 3, "savage_assault": 2,
                        "archery_attack": 1, "god_salvation": 1, "amazing_grace": 2}
PHYSICAL_CARD_COUNTS = {**EXPANDED_CARD_COUNTS, "indulgence": 3,
                        "supply_shortage": 2, "lightning": 1}
RULESETS = {"v0.1": CARD_COUNTS, "v0.2": EXPANDED_CARD_COUNTS,
            "v0.3": PHYSICAL_CARD_COUNTS}


_LOG_SCALARS = (str, int, float, bool, type(None))


def _copy_log_value(value):
    """Fast path for the engine's JSON-like event payloads."""
    kind = type(value)
    if kind in _LOG_SCALARS:
        return value
    if kind is list:
        return [_copy_log_value(item) for item in value]
    if kind is dict:
        return {key: _copy_log_value(item) for key, item in value.items()}
    return deepcopy(value)


def _visible_event_snapshot(event):
    snapshot = event.copy()
    snapshot.pop("visible_to", None)
    for key, value in snapshot.items():
        if type(value) not in _LOG_SCALARS:
            snapshot[key] = _copy_log_value(value)
    return snapshot


def _discard_multisets(hand, excess: int) -> list[tuple[str, ...]]:
    """Enumerate distinct kind counts, preserving the old action order."""
    if excess == 1:
        return [(kind,) for kind in dict.fromkeys(map(card_kind, hand))]
    positions = defaultdict(list)
    for index, card in enumerate(hand):
        positions[card_kind(card)].append(index)
    kinds = sorted(positions)
    if len(kinds) == 1:
        return [(kinds[0],) * excess]
    counts = [0] * len(kinds)
    suffix = [0] * (len(kinds) + 1)
    for i in range(len(kinds) - 1, -1, -1):
        suffix[i] = suffix[i + 1] + len(positions[kinds[i]])
    rows = []

    def visit(i: int, remaining: int) -> None:
        if i == len(kinds):
            # For these counts, the old algorithm first found the tuple of
            # indices made from the earliest occurrences of each kind.
            first = tuple(sorted(j for k, n in zip(kinds, counts) for j in positions[k][:n]))
            cards = tuple(k for k, n in zip(kinds, counts) for _ in range(n))
            rows.append((first, cards))
            return
        low = max(0, remaining - suffix[i + 1])
        high = min(remaining, len(positions[kinds[i]]))
        for n in range(low, high + 1):
            counts[i] = n
            visit(i + 1, remaining - n)

    visit(0, excess)
    rows.sort()
    return [cards for _, cards in rows]


class Game:
    def __new__(cls, seed=None, ruleset="v0.1"):
        if cls is Game and ruleset == "v0.2":
            from .expanded import ExpandedGame
            return object.__new__(ExpandedGame)
        if cls is Game and ruleset == "v0.3":
            from .physical import PhysicalGame
            return object.__new__(PhysicalGame)
        return object.__new__(cls)

    def __init__(self, seed: int | None = None, ruleset: str = "v0.1"):
        if ruleset not in RULESETS:
            raise ValueError(f"Unknown ruleset: {ruleset}")
        self.ruleset = ruleset
        self.card_counts = dict(RULESETS[ruleset])
        self.seed = seed
        self.rng = random.Random(seed)
        self.reset(seed)

    def reset(self, seed: int | None = None) -> dict[str, Any]:
        if seed is not None:
            self.seed = seed
        self.rng = random.Random(self.seed)
        self.policy_rng = random.Random(None if self.seed is None else self.seed ^ 0x5A17)
        self.deck = self._make_deck()
        self.rng.shuffle(self.deck)
        self.players = [self._new_player(i) for i in range(4)]
        self.discard_pile: list[str] = []
        self.resolving: list[str] = []
        self.log: list[dict[str, Any]] = []
        self.record_log: bool = True
        self.turn_count = 0
        self.current = 0
        self.phase: str | None = None
        self.active_uses = 0
        self.kills_used = 0
        self.pending: dict[str, Any] | None = None
        self.terminal = False
        self.winner: int | None = None  # team number 0/1; None is draw/not terminal

        # Deal four rounds, seat order 1 -> 4.
        for _ in range(4):
            for p in range(4):
                self.players[p]["hand"].append(self.deck.pop())
        self._event("game_start", public=True)
        self._begin_turn(0, first_turn=True)
        self._advance_automatic()
        return self.observe(self.current)

    def _make_deck(self) -> list[str]:
        """Build the current ruleset's deck; physical rules override this hook."""
        return [card for card, count in self.card_counts.items() for _ in range(count)]

    @staticmethod
    def _new_player(seat: int) -> dict[str, Any]:
        return {
            "seat": seat,
            "team": 0 if seat in (0, 3) else 1,
            "hp": 4,
            "alive": True,
            "hand": [],
            "equipment": {"weapon": None, "offensive_horse": None, "defensive_horse": None},
        }

    def _event(self, kind: str, public: bool = True, visible_to: list[int] | None = None, **data: Any) -> None:
        if not getattr(self, "record_log", True):
            return
        event = {"kind": kind, **data}
        if public or visible_to is not None:
            event["visible_to"] = None if public else list(visible_to or [])
            self.log.append(event)
    def _alive(self, seat: int) -> bool:
        return self.players[seat]["alive"]

    def _team_alive(self, team: int) -> list[int]:
        return [p["seat"] for p in self.players if p["alive"] and p["team"] == team]

    def _check_winner(self) -> None:
        alive_teams = [team for team in (0, 1) if self._team_alive(team)]
        if len(alive_teams) == 1:
            self.terminal = True
            self.winner = alive_teams[0]
            self.phase = None
            self._event("team_win", team=self.winner)

    def _begin_turn(self, seat: int, first_turn: bool = False) -> None:
        self.current = seat
        self.turn_count += 1
        self.active_uses = 0
        self.kills_used = 0
        self.phase = "draw"
        amount = 1 if first_turn else 2
        self._draw_cards(seat, amount)
        self._event("turn_start", seat=seat, turn=self.turn_count, drawn=amount)
        self.phase = PLAY

    def _next_alive(self, seat: int) -> int | None:
        for offset in range(1, 5):
            candidate = (seat + offset) % 4
            if self._alive(candidate):
                return candidate
        return None

    def _end_turn(self) -> None:
        self._check_winner()
        if self.terminal:
            return
        if self.turn_count >= 200:
            self.terminal = True
            self.winner = None
            self.phase = None
            self._event("draw_limit", turns=self.turn_count)
            return
        nxt = self._next_alive(self.current)
        if nxt is None:
            self.terminal = True
            return
        self._begin_turn(nxt)

    def _draw_cards(self, seat: int, amount: int) -> None:
        for _ in range(amount):
            if not self.deck and self.discard_pile:
                self.deck = self.discard_pile
                self.discard_pile = []
                self.rng.shuffle(self.deck)
                self._event("reshuffle", public=True)
            if not self.deck:
                break
            card = self.deck.pop()
            self.players[seat]["hand"].append(card)
            self._event("draw", seat=seat, count=1)

    def distance(self, source: int, target: int) -> int:
        if source == target:
            return 0
        living = [p["seat"] for p in self.players if p["alive"]]
        if len(living) <= 2:
            base = 1
        else:
            i, j = living.index(source), living.index(target)
            around = len(living)
            clockwise = (j - i) % around
            base = min(clockwise, around - clockwise)
        source_horse = int(self.players[source]["equipment"]["offensive_horse"] is not None)
        target_horse = int(self.players[target]["equipment"]["defensive_horse"] is not None)
        return max(1, base - source_horse + target_horse)

    def attack_range(self, seat: int) -> int:
        return 2 if self.players[seat]["equipment"]["weapon"] else 1

    def _hand_count(self, seat: int) -> int:
        return len(self.players[seat]["hand"])

    def _target_has_any_card(self, seat: int) -> bool:
        return bool(self.players[seat]["hand"]) or any(self.players[seat]["equipment"].values())

    def _equipment_actions(self, target: int, card: str, action_type: str) -> list[dict[str, Any]]:
        actions = []
        for slot, equipped in self.players[target]["equipment"].items():
            if equipped is not None:
                actions.append({"type": action_type, "card": card, "target": target, "choice": slot})
        return actions

    def legal_actions(self, seat: int | None = None) -> list[dict[str, Any]]:
        if self.terminal:
            return []
        seat = self.current if seat is None else seat
        if seat != self.current:
            return []
        player = self.players[seat]
        hand = card_kind_counts(player["hand"])
        actions: list[dict[str, Any]] = []

        if self.phase == PLAY:
            if self.active_uses >= 10:
                return []
            if hand["kill"] and self.kills_used < 1:
                for target in range(4):
                    if (self._alive(target) and self.players[target]["team"] != player["team"]
                            and self.distance(seat, target) <= self.attack_range(seat)):
                        actions.append({"type": "use_kill", "target": target})
            if hand["peach"] and player["hp"] < 4:
                actions.append({"type": "use_peach"})
            if hand["draw2"]:
                actions.append({"type": "use_draw2"})
            if hand["dismantle"]:
                for target in range(4):
                    if self._alive(target) and self.players[target]["team"] != player["team"]:
                        if self._hand_count(target):
                            actions.append({"type": "use_dismantle", "target": target, "choice": "random_hand"})
                        actions.extend(self._equipment_actions(target, "dismantle", "use_dismantle"))
            if hand["steal"]:
                for target in range(4):
                    if (self._alive(target) and self.players[target]["team"] != player["team"]
                            and self.distance(seat, target) == 1):
                        if self._hand_count(target):
                            actions.append({"type": "use_steal", "target": target, "choice": "random_hand"})
                        actions.extend(self._equipment_actions(target, "steal", "use_steal"))
            for card, slot in (("weapon", "weapon"), ("offensive_horse", "offensive_horse"),
                               ("defensive_horse", "defensive_horse")):
                if hand[card]:
                    actions.append({"type": "equip", "card": card, "slot": slot})
            actions.append({"type": "end_play"})

        elif self.phase == DISCARD:
            excess = len(player["hand"]) - player["hp"]
            if excess <= 0:
                return []
            actions.extend({"type": "discard", "cards": list(cards)}
                           for cards in _discard_multisets(player["hand"], excess))

        elif self.phase == DODGE:
            target = self.pending["target"]
            if seat == target:
                if hand["dodge"]:
                    actions.append({"type": "play_dodge"})
                actions.append({"type": "pass"})

        elif self.phase in (DYING_SELF, DYING_ALLY):
            if hand["peach"]:
                actions.append({"type": "play_rescue_peach"})
            actions.append({"type": "pass"})

        return actions

    def current_player(self) -> int | None:
        return None if self.terminal else self.current

    def observe(self, seat: int, legal_actions: list[dict[str, Any]] | None = None) -> dict[str, Any]:
        """Return only public information plus this player's own private hand."""
        own = self.players[seat]
        if legal_actions is not None:
            actions_out = [dict(a, cards=list(a["cards"])) if "cards" in a else dict(a) for a in legal_actions]
        elif seat == self.current:
            actions_out = [dict(a, cards=list(a["cards"])) if "cards" in a else dict(a) for a in self.legal_actions()]
        else:
            actions_out = []
        return {
            "ruleset": self.ruleset,
            "card_counts": dict(self.card_counts),
            "resolving": list(self.resolving),
            "viewer": seat,
            "team": own["team"],
            "current_player": self.current,
            "phase": self.phase,
            "turn_count": self.turn_count,
            "active_uses": self.active_uses,
            "kills_used": self.kills_used,
            "players": [
                {"seat": p["seat"], "team": p["team"], "hp": p["hp"], "alive": p["alive"],
                 "hand_count": len(p["hand"]), "hand": list(p["hand"]) if p["seat"] == seat else None,
                 "equipment": dict(p["equipment"])} for p in self.players
            ],
            "deck_count": len(self.deck),
            "discard_pile": list(self.discard_pile),
            "pending": dict(self.pending) if self.pending is not None else None,
            "log": [
                _visible_event_snapshot(event)
                for event in self.log
                if event.get("visible_to") is None or seat in event["visible_to"]
            ],
            "legal_actions": actions_out,
            "terminal": self.terminal,
            "winner": self.winner,
        }

    def full_state(self) -> dict[str, Any]:
        """Debug/test snapshot; do not pass this to a playing agent."""
        return {
            "ruleset": self.ruleset, "card_counts": dict(self.card_counts),
            "deck": list(self.deck), "players": deepcopy(self.players),
            "discard_pile": list(self.discard_pile), "resolving": list(self.resolving),
            "phase": self.phase, "current": self.current, "pending": deepcopy(self.pending),
            "turn_count": self.turn_count, "active_uses": self.active_uses,
            "kills_used": self.kills_used, "terminal": self.terminal, "winner": self.winner,
        }

    def _consume_hand_card(self, seat: int, card: str, to_resolving: bool = True):
        hand = self.players[seat]["hand"]
        physical = next((held for held in hand if card_kind(held) == card), None)
        if physical is None:
            raise IllegalAction(f"Card not in hand: {card}")
        hand.remove(physical)
        # Public action identity lets observers retire previously known copies
        # from this player's hidden hand without exposing the rest of the hand.
        self._event("card_played", seat=seat, card=physical)
        if to_resolving:
            self.resolving.append(physical)
        return physical

    def _finish_resolving(self) -> None:
        self.discard_pile.extend(self.resolving)
        self.resolving.clear()

    def _start_dying(self, victim: int, attacker: int) -> None:
        self.pending = {"kind": "dying", "victim": victim, "attacker": attacker, "self_passed": False}
        self.current = victim
        self.phase = DYING_SELF
        self._advance_automatic()

    def _finish_kill(self) -> None:
        self._finish_resolving()
        self.pending = None
        self._check_winner()
        if not self.terminal:
            self.current = self._kill_attacker
            self.phase = PLAY
            self._advance_automatic()

    def _advance_automatic(self) -> None:
        """Advance forced/automatic events until a player has a real choice."""
        while not self.terminal:
            if self.phase == PLAY:
                if self.active_uses >= 10:
                    self.phase = DISCARD
                    continue
                # Skip a meaningless node when ending play is the only option.
                meaningful = [a for a in self.legal_actions() if a["type"] != "end_play"]
                if not meaningful:
                    self.phase = DISCARD
                    continue
                return
            if self.phase == DISCARD:
                excess = len(self.players[self.current]["hand"]) - self.players[self.current]["hp"]
                if excess > 0:
                    return
                self._event("discard_skipped", seat=self.current)
                self._end_turn()
                continue
            if self.phase == DODGE:
                if not card_kind_counts(self.players[self.current]["hand"])["dodge"]:
                    self._event("no_dodge", seat=self.current)
                    self._resolve_unblocked_kill()
                    continue
                return
            if self.phase == DYING_SELF:
                victim = self.pending["victim"]
                if not self._alive(victim) or not card_kind_counts(self.players[victim]["hand"])["peach"]:
                    self.pending["self_passed"] = True
                    ally = self._ally(victim)
                    if ally is not None and card_kind_counts(self.players[ally]["hand"])["peach"]:
                        self.current = ally
                        self.phase = DYING_ALLY
                        continue
                    self._kill_player(victim)
                    self._finish_kill()
                    continue
                return
            if self.phase == DYING_ALLY:
                victim = self.pending["victim"]
                ally = self._ally(victim)
                if ally is None or not card_kind_counts(self.players[ally]["hand"])["peach"]:
                    self._kill_player(victim)
                    self._finish_kill()
                    continue
                return
            return

    def _ally(self, seat: int) -> int | None:
        team = self.players[seat]["team"]
        return next((p["seat"] for p in self.players if p["team"] == team and p["seat"] != seat and p["alive"]), None)

    def _resolve_unblocked_kill(self) -> None:
        victim = self.pending["target"]
        attacker = self.pending["attacker"]
        self.players[victim]["hp"] -= 1
        self._event("damage", source=attacker, target=victim, amount=1, hp=self.players[victim]["hp"])
        if self.players[victim]["hp"] <= 0:
            self._start_dying(victim, attacker)
        else:
            self._finish_kill()

    def _kill_player(self, seat: int) -> None:
        player = self.players[seat]
        player["alive"] = False
        cards = list(player["hand"])
        player["hand"].clear()
        cards.extend(card for card in player["equipment"].values() if card)
        player["equipment"] = {"weapon": None, "offensive_horse": None, "defensive_horse": None}
        self.discard_pile.extend(cards)
        self._event("death", seat=seat, revealed=cards)

    def step(self, action: dict[str, Any], return_obs: bool = True) -> dict[str, Any] | None:
        if self.terminal:
            raise IllegalAction("Game is over")
        legal = self.legal_actions()
        if action not in legal:
            raise IllegalAction(f"Illegal action for phase {self.phase}: {action}; legal={legal}")
        seat = self.current
        kind = action["type"]

        if kind == "end_play":
            self.phase = DISCARD
            self._event("end_play", seat=seat)
        elif kind == "discard":
            discarded = []
            for card in action["cards"]:
                hand = self.players[seat]["hand"]
                physical = next((held for held in hand if card_kind(held) == card), None)
                if physical is None:
                    raise IllegalAction(f"Card not in hand for discard: {card}")
                hand.remove(physical)
                self.discard_pile.append(physical)
                discarded.append(physical)
            self._event("discard", seat=seat, cards=list(action["cards"]))
            self._end_turn()
        elif kind == "use_kill":
            self._consume_hand_card(seat, "kill")
            self.active_uses += 1
            self.kills_used += 1
            self._kill_attacker = seat
            self.pending = {"kind": "kill", "attacker": seat, "target": action["target"]}
            self.current = action["target"]
            self.phase = DODGE
            self._event("use_kill", source=seat, target=action["target"])
        elif kind == "play_dodge":
            self._consume_hand_card(seat, "dodge")
            self._event("dodge", seat=seat)
            self._finish_kill()
        elif kind == "pass" and self.phase == DODGE:
            self._event("decline_dodge", seat=seat)
            self._resolve_unblocked_kill()
        elif kind == "use_peach":
            self._consume_hand_card(seat, "peach")
            self.active_uses += 1
            self.players[seat]["hp"] = min(4, self.players[seat]["hp"] + 1)
            self._finish_resolving()
            self._event("heal", seat=seat, hp=self.players[seat]["hp"])
        elif kind == "play_rescue_peach":
            victim = self.pending["victim"]
            self._consume_hand_card(seat, "peach")
            self.players[victim]["hp"] = 1
            self._finish_resolving()
            self._event("rescue", rescuer=seat, victim=victim)
            self._finish_kill()
        elif kind == "pass" and self.phase in (DYING_SELF, DYING_ALLY):
            self._event("decline_rescue", seat=seat, victim=self.pending["victim"])
            victim = self.pending["victim"]
            if self.phase == DYING_SELF:
                self.pending["self_passed"] = True
                ally = self._ally(victim)
                if ally is not None and card_kind_counts(self.players[ally]["hand"])["peach"]:
                    self.current = ally
                    self.phase = DYING_ALLY
                else:
                    self._kill_player(victim)
                    self._finish_kill()
            else:
                self._kill_player(victim)
                self._finish_kill()
        elif kind in ("use_draw2", "use_dismantle", "use_steal"):
            card = {"use_draw2": "draw2", "use_dismantle": "dismantle", "use_steal": "steal"}[kind]
            self._consume_hand_card(seat, card)
            self.active_uses += 1
            if kind == "use_draw2":
                self._draw_cards(seat, 2)
            else:
                target = action["target"]
                choice = action["choice"]
                if kind == "use_steal":
                    # Publicly expose the affected hand, not the stolen card.
                    self._event("steal_attempt", source=seat, target=target, choice=choice)
                if choice == "random_hand":
                    stolen = self.rng.choice(self.players[target]["hand"])
                    self.players[target]["hand"].remove(stolen)
                    if kind == "use_dismantle":
                        self.discard_pile.append(stolen)
                        self._event("dismantled_hand", source=seat, target=target, card=stolen)
                    else:
                        self.players[seat]["hand"].append(stolen)
                        self._event("stolen_hand", public=False, visible_to=[seat, target],
                                   source=seat, target=target, card=stolen)
                else:
                    stolen = self.players[target]["equipment"][choice]
                    self.players[target]["equipment"][choice] = None
                    if kind == "use_dismantle":
                        self.discard_pile.append(stolen)
                        self._event("dismantled_equipment", source=seat, target=target, slot=choice, card=stolen)
                    else:
                        self.players[seat]["hand"].append(stolen)
                        self._event("stolen_equipment", source=seat, target=target, slot=choice, card=stolen)
            self._finish_resolving()
        elif kind == "equip":
            card, slot = action["card"], action["slot"]
            physical = self._consume_hand_card(seat, card, to_resolving=False)
            old = self.players[seat]["equipment"][slot]
            if old:
                self.discard_pile.append(old)
            self.players[seat]["equipment"][slot] = physical
            self.active_uses += 1
            self._event("equip", seat=seat, card=physical, replaced=old)
        else:
            raise IllegalAction(f"Unhandled action: {action}")

        self._advance_automatic()
        if not return_obs:
            return None
        return self.observe(self.current) if not self.terminal else {
            "terminal": True, "winner": self.winner, "turn_count": self.turn_count
        }

    def clone(self, include_log: bool = True) -> "Game":
        """Return an independent copy for search rollouts without full deepcopy overhead."""
        copy_game = object.__new__(type(self))
        copy_game.ruleset = self.ruleset
        copy_game.card_counts = self.card_counts
        copy_game.seed = self.seed
        rng = random.Random()
        rng.setstate(self.rng.getstate())
        copy_game.rng = rng
        policy_rng = random.Random()
        policy_rng.setstate(self.policy_rng.getstate())
        copy_game.policy_rng = policy_rng
        copy_game.deck = list(self.deck)
        copy_game.players = [
            {
                "seat": p["seat"],
                "team": p["team"],
                "hp": p["hp"],
                "alive": p["alive"],
                "hand": list(p["hand"]),
                "equipment": dict(p["equipment"]),
            }
            for p in self.players
        ]
        copy_game.discard_pile = list(self.discard_pile)
        copy_game.resolving = list(self.resolving)
        copy_game.log = deepcopy(self.log) if (include_log and self.log) else []
        copy_game.record_log = include_log and getattr(self, "record_log", True)
        copy_game.turn_count = self.turn_count
        copy_game.current = self.current
        copy_game.phase = self.phase
        copy_game.active_uses = self.active_uses
        copy_game.kills_used = self.kills_used
        copy_game.pending = dict(self.pending) if self.pending is not None else None
        copy_game.terminal = self.terminal
        copy_game.winner = self.winner
        if hasattr(self, "_kill_attacker"):
            copy_game._kill_attacker = self._kill_attacker
        return copy_game

    def card_conservation(self) -> Counter:
        cards = list(self.deck) + list(self.discard_pile) + list(self.resolving)
        for player in self.players:
            cards.extend(player["hand"])
            cards.extend(card for card in player["equipment"].values() if card)
        return card_kind_counts(cards)

    def run_random_game(self, max_decisions: int = 10000) -> dict[str, Any]:
        decisions = 0
        while not self.terminal and decisions < max_decisions:
            actions = self.legal_actions()
            if not actions:
                raise RuntimeError(f"No legal action at nonterminal state: {self.phase} seat={self.current}")
            self.step(self.policy_rng.choice(actions))
            decisions += 1
        if not self.terminal:
            raise RuntimeError("Decision safety limit reached; possible engine loop")
        return {"winner": self.winner, "turn_count": self.turn_count, "decisions": decisions}


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Run random legal games for the simplified 2v2 rules.")
    parser.add_argument("--games", type=int, default=1)
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args()
    wins = [0, 0]
    draws = 0
    turns = []
    for i in range(args.games):
        game = Game(args.seed + i)
        result = game.run_random_game()
        turns.append(result["turn_count"])
        if result["winner"] is None:
            draws += 1
        else:
            wins[result["winner"]] += 1
        print(f"game={i + 1} result={result}")
    print({"team_0_wins": wins[0], "team_1_wins": wins[1], "draws": draws,
           "average_turns": sum(turns) / len(turns) if turns else 0})


