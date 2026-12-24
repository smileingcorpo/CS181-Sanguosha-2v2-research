"""v0.2 cards: explicit sequential effects, responses, rescue and public draft.

Legacy Game remains the default. Game(..., ruleset="v0.2") constructs this
subclass; frozen v0.1 simulations and feature codecs retain their semantics.
"""
from collections import Counter
from copy import deepcopy
from .engine import Game, PLAY, DODGE, DYING_SELF, DYING_ALLY, IllegalAction, card_kind, card_kind_counts

RESPOND_KILL = "respond_kill"
GRACE = "choose_grace"
NEW_CARDS = ("duel", "savage_assault", "archery_attack", "god_salvation", "amazing_grace")


class ExpandedGame(Game):
    def __init__(self, seed=None, ruleset="v0.2"):
        super().__init__(seed, ruleset)

    def reset(self, seed=None):
        self.effect = None
        self.public_pool = []
        return super().reset(seed)

    def observe(self, seat, legal_actions=None):
        obs = super().observe(seat, legal_actions=legal_actions)
        if self.effect is None:
            obs["effect"] = None
        else:
            eff = dict(self.effect)
            if "targets" in eff:
                eff["targets"] = list(eff["targets"])
            obs["effect"] = eff
        obs["public_pool"] = list(self.public_pool)
        return obs

    def clone(self, include_log: bool = True):
        copy_game = super().clone(include_log=include_log)
        if self.effect is None:
            copy_game.effect = None
        else:
            eff = dict(self.effect)
            if "targets" in eff:
                eff["targets"] = list(eff["targets"])
            copy_game.effect = eff
        copy_game.public_pool = list(self.public_pool)
        return copy_game

    def full_state(self):
        return {**super().full_state(), "effect": deepcopy(self.effect),
                "public_pool": list(self.public_pool)}

    def card_conservation(self):
        return super().card_conservation() + Counter(self.public_pool)

    def legal_actions(self, seat=None):
        seat = self.current if seat is None else seat
        if self.terminal or seat != self.current:
            return []
        if self.phase == RESPOND_KILL:
            return ([{"type": "play_response_kill"}] if card_kind_counts(self.players[seat]["hand"])["kill"] else []) + [{"type": "pass"}]
        if self.phase == GRACE:
            return [{"type": "choose_grace", "card": c}
                    for c in sorted({card_kind(card) for card in self.public_pool})]
        actions = super().legal_actions(seat)
        if self.phase != PLAY or self.active_uses >= 10:
            return actions
        hand = card_kind_counts(self.players[seat]["hand"])
        added = []
        if hand["duel"]:
            added += [{"type": "use_duel", "target": p["seat"]} for p in self.players
                      if p["alive"] and p["team"] != self.players[seat]["team"]]
        for card in NEW_CARDS[1:]:
            if hand[card]:
                added.append({"type": "use_" + card})
        # Preserve the legacy ordering, placing new card actions before end_play.
        if actions and actions[-1]["type"] == "end_play":
            return actions[:-1] + added + actions[-1:]
        return actions + added

    def _take_public_card(self):
        if not self.deck and self.discard_pile:
            self.deck, self.discard_pile = self.discard_pile, []
            self.rng.shuffle(self.deck)
            self._event("reshuffle")
        return self.deck.pop() if self.deck else None

    def _finish_effect(self):
        owner = self.effect["turn_owner"]
        self._finish_resolving()
        self.discard_pile.extend(self.public_pool)
        self.public_pool.clear()
        self.effect = None
        self.pending = None
        if not self.terminal:
            self._check_winner()
        if not self.terminal:
            self.current = owner
            self.phase = PLAY
            if not self._alive(owner):
                self._end_turn()

    def _prompt_effect(self):
        effect = self.effect
        kind = effect["kind"]
        if kind in ("duel", "kill"):
            target = effect["responder"]
            attacker = effect["opponent"]
        else:
            queue = effect["targets"]
            while effect["index"] < len(queue) and not self._alive(queue[effect["index"]]):
                effect["index"] += 1
            if effect["index"] == len(queue) or (kind == "amazing_grace" and not self.public_pool):
                self._finish_effect()
                return
            target, attacker = queue[effect["index"]], effect["source"]
        self.current = target
        self.pending = {"kind": kind, "attacker": attacker, "target": target}
        self.phase = GRACE if kind == "amazing_grace" else (RESPOND_KILL if kind in ("duel", "savage_assault") else DODGE)

    def _finish_kill(self):
        # Called after one damage/rescue/death, or one successful Dodge.
        if self.effect is None:
            return super()._finish_kill()
        self._check_winner()
        if self.terminal or self.effect["kind"] in ("kill", "duel"):
            self._finish_effect()
        else:
            self.effect["index"] += 1
            self._prompt_effect()

    def _resolve_unblocked_kill(self):
        if self.effect is None:
            return super()._resolve_unblocked_kill()
        victim, attacker = self.pending["target"], self.pending["attacker"]
        self.players[victim]["hp"] -= 1
        self._event("damage", source=attacker, target=victim, amount=1, hp=self.players[victim]["hp"])
        if self.players[victim]["hp"] <= 0:
            self._start_dying(victim, attacker)
        else:
            self._finish_kill()

    def _advance_automatic(self):
        while not self.terminal:
            if self.phase == RESPOND_KILL:
                if any(card_kind(c) == "kill" for c in self.players[self.current]["hand"]):
                    return
                self._event("no_response_kill", seat=self.current)
                self._resolve_unblocked_kill()
                continue
            if self.phase == GRACE:
                if self.public_pool:
                    return
                self._finish_effect()
                continue
            super()._advance_automatic()
            if self.phase not in (RESPOND_KILL, GRACE):
                return

    def _start_card(self, seat, card, action):
        self._consume_hand_card(seat, card)
        self.active_uses += 1
        self._event("use_" + card, source=seat, **({"target": action["target"]} if "target" in action else {}))
        if card == "god_salvation":
            for offset in range(4):
                target = (seat + offset) % 4
                p = self.players[target]
                if p["alive"] and p["hp"] < 4:
                    p["hp"] += 1
                    self._event("heal", seat=target, hp=p["hp"], source=seat)
            self._finish_resolving()
            return
        self.effect = {"kind": card, "source": seat, "turn_owner": seat}
        if card in ("duel", "kill"):
            self.effect.update(responder=action["target"], opponent=seat)
            if card == "kill":
                self.kills_used += 1
                self._kill_attacker = seat
        else:
            offsets = range(4) if card == "amazing_grace" else range(1, 4)
            targets = [(seat + i) % 4 for i in offsets if self._alive((seat + i) % 4)]
            self.effect.update(targets=targets, index=0)
            if card == "amazing_grace":
                for _ in targets:
                    drawn = self._take_public_card()
                    if drawn is None:
                        break
                    self.public_pool.append(drawn)
                self._event("grace_reveal", source=seat, cards=list(self.public_pool))
        self._prompt_effect()

    def step(self, action, return_obs: bool = True):
        if self.terminal or action not in self.legal_actions():
            raise IllegalAction(f"Illegal action for phase {self.phase}: {action}")
        kind, seat = action["type"], self.current
        if kind in {"use_" + c for c in (*NEW_CARDS, "kill")}:
            self._start_card(seat, kind[4:], action)
        elif kind in ("play_response_kill", "play_dodge"):
            card = "kill" if kind == "play_response_kill" else "dodge"
            physical = self._consume_hand_card(seat, card, to_resolving=False)
            self.discard_pile.append(physical)
            self._event("response", seat=seat, card=card)
            if self.effect["kind"] == "duel":
                self.effect["responder"], self.effect["opponent"] = self.effect["opponent"], seat
                self._prompt_effect()
            else:
                self._finish_kill()
        elif kind == "pass" and self.phase in (RESPOND_KILL, DODGE):
            self._event("decline_response", seat=seat, card="kill" if self.phase == RESPOND_KILL else "dodge")
            self._resolve_unblocked_kill()
        elif kind == "play_rescue_peach":
            victim = self.pending["victim"]
            physical = self._consume_hand_card(seat, "peach", to_resolving=False)
            self.discard_pile.append(physical)
            self.players[victim]["hp"] = 1
            self._event("rescue", rescuer=seat, victim=victim)
            self._finish_kill()
        elif kind == "choose_grace":
            card = action["card"]
            physical = next(c for c in self.public_pool if card_kind(c) == card)
            self.public_pool.remove(physical)
            self.players[seat]["hand"].append(physical)
            self._event("grace_pick", seat=seat, card=physical)
            self.effect["index"] += 1
            self._prompt_effect()
        else:
            return super().step(action, return_obs=return_obs)
        self._advance_automatic()
        if not return_obs:
            return None
        return self.observe(self.current) if not self.terminal else {"terminal": True, "winner": self.winner, "turn_count": self.turn_count}
