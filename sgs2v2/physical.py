'''v0.3 physical cards, delayed tactics, and automatic judgments.

This is the final card-expansion layer for the project.  v0.1 and v0.2 keep
their original string cards and behavior; v0.3 adds physical card identity,
public judgment areas, and three delayed tactics without adding generals or
skills.
'''
from __future__ import annotations

from collections import Counter
import random
from typing import Any

from .engine import PHYSICAL_CARD_COUNTS, Game, PLAY, DISCARD, IllegalAction, card_kind, card_kind_counts
from .expanded import ExpandedGame


SUITS = ('spade', 'heart', 'club', 'diamond')
DELAYED_CARDS = ('indulgence', 'supply_shortage', 'lightning')


class PhysicalCard:
    '''A physical card; equality and hashing use its unique identity.'''

    __slots__ = ('kind', 'suit', 'rank', 'serial', 'card_id', '_info')

    def __init__(self, kind: str, suit: str, rank: int, serial: int):
        self.kind = kind
        self.suit = suit
        self.rank = rank
        self.serial = serial
        self.card_id = f'v03-{serial:03d}'
        self._info = {
            'kind': kind,
            'suit': suit,
            'rank': rank,
            'card_id': self.card_id,
        }

    def __str__(self) -> str:
        return self.kind

    def __repr__(self) -> str:
        return f'PhysicalCard({self.kind!r}, {self.suit!r}, {self.rank}, {self.card_id!r})'

    def __hash__(self) -> int:
        return hash(self.card_id)

    def __eq__(self, other) -> bool:
        return isinstance(other, PhysicalCard) and self.card_id == other.card_id

    def __deepcopy__(self, memo):
        copied = type(self)(self.kind, self.suit, self.rank, self.serial)
        memo[id(self)] = copied
        return copied

    def info(self) -> dict[str, Any]:
        return dict(self._info)


def card_info(card: str | PhysicalCard) -> dict[str, Any]:
    if isinstance(card, PhysicalCard):
        return card.info()
    return {'kind': getattr(card, 'kind', str(card)), 'suit': None,
            'rank': None, 'card_id': None}


def card_from_info(value: dict[str, Any]) -> PhysicalCard:
    if value.get('card_id') is None:
        raise ValueError('Physical card information must include a card_id')
    serial = int(str(value['card_id']).removeprefix('v03-'))
    return PhysicalCard(value['kind'], value['suit'], int(value['rank']), serial)


def build_physical_deck(counts: dict[str, int] | None = None) -> list[PhysicalCard]:
    '''Build a deterministic custom physical deck with unique card IDs.'''
    counts = counts or PHYSICAL_CARD_COUNTS
    kinds = [kind for kind, count in counts.items() for _ in range(count)]
    # Keep judgment attributes independent from contiguous card-kind blocks.
    random.Random(0x2A2).shuffle(kinds)
    deck: list[PhysicalCard] = []
    for serial, kind in enumerate(kinds, 1):
        suit = SUITS[(serial - 1) % len(SUITS)]
        rank = ((serial * 7 + 2) % 13) + 1
        deck.append(PhysicalCard(kind, suit, rank, serial))
    return deck


def _known_acquisitions(log: list[dict[str, Any]], viewer: int) -> dict[int, dict[str, tuple[int, PhysicalCard]]]:
    """Return surviving exact acquisitions and positions in the visible log."""
    known: dict[int, dict[str, tuple[int, PhysicalCard]]] = {}

    def remove(seat: int | None, card_id: str | None) -> None:
        if seat is not None and card_id is not None:
            known.setdefault(seat, {}).pop(card_id, None)

    for index, event in enumerate(log):
        kind = event.get('kind')
        if kind == 'card_played':
            info = event.get('card_info') or {}
            remove(event.get('seat'), info.get('card_id'))
        elif kind == 'discard':
            for info in event.get('card_details', ()):
                remove(event.get('seat'), info.get('card_id'))
        elif kind == 'dismantled_hand':
            info = event.get('card_info') or {}
            remove(event.get('target'), info.get('card_id'))
        elif kind == 'steal_attempt' and event.get('choice') == 'random_hand':
            if viewer not in (event.get('source'), event.get('target')):
                known.pop(event.get('target'), None)
        elif kind == 'stolen_hand':
            info = event.get('card_info') or {}
            card_id = info.get('card_id')
            remove(event.get('target'), card_id)
            if viewer == event.get('target') and event.get('source') != viewer and card_id:
                known.setdefault(event['source'], {})[card_id] = (index, card_from_info(info))
        elif kind == 'stolen_equipment':
            source = event.get('source')
            info = event.get('card_info') or {}
            if source is not None and source != viewer and info.get('card_id'):
                known.setdefault(source, {})[info['card_id']] = (index, card_from_info(info))
        elif kind == 'grace_pick' and event.get('seat') != viewer:
            info = event.get('card_info') or {}
            if info.get('card_id'):
                known.setdefault(event['seat'], {})[info['card_id']] = (index, card_from_info(info))
        elif kind == 'death':
            known.pop(event.get('seat'), None)
    known.pop(viewer, None)
    return {seat: cards for seat, cards in known.items() if cards}


def known_physical_cards_by_seat(log: list[dict[str, Any]], viewer: int) -> dict[int, dict[str, PhysicalCard]]:
    """Track exact physical cards that visible history guarantees are held."""
    return {seat: {card_id: card for card_id, (_, card) in cards.items()}
            for seat, cards in _known_acquisitions(log, viewer).items()}


def _visible_hand_delta(event: dict[str, Any], seat: int, viewer: int) -> int:
    kind = event['kind']
    if kind == 'draw' and event['seat'] == seat:
        return event['count']
    if kind in ('grace_pick', 'card_played', 'discard') and event['seat'] == seat:
        if kind == 'discard':
            return -len(event['cards'])
        return 1 if kind == 'grace_pick' else -1
    if kind == 'dismantled_hand':
        return -int(event['target'] == seat)
    if kind == 'stolen_equipment':
        return int(event['source'] == seat)
    if kind == 'stolen_hand' or (kind == 'steal_attempt' and event['choice'] == 'random_hand'
                                and viewer not in (event['source'], event['target'])):
        return int(event['source'] == seat) - int(event['target'] == seat)
    return 0


def _sample_hand_order(anonymous, known_slots, log, seat, viewer, rng):
    """Sample anonymous surviving slots, leaving exact acquisitions fixed.

    In reverse time, undo public removals by restoring anonymous slots. Undo
    acquisitions by choosing whether that slot survives in the sampled hand.
    This is an exchangeable approximation for unobserved identities, not use
    of the true hand order or a posterior conditioned on the card played.
    """
    if not known_slots:
        return anonymous
    cards = anonymous[:]
    rng.shuffle(cards)
    population = len(cards)
    newest_first = []
    for index in range(len(log) - 1, min(known_slots) - 1, -1):
        if index in known_slots:
            newest_first.append(known_slots[index])
            continue
        delta = _visible_hand_delta(log[index], seat, viewer)
        if delta < 0:
            population -= delta
        for _ in range(max(0, delta)):
            if not population:
                break  # A synthetic or partial history can omit events.
            if len(cards) and rng.randrange(population) < len(cards):
                newest_first.append(cards.pop())
            population -= 1
    return list(reversed(newest_first + cards))


def sample_physical_world(obs: dict[str, Any], sampled_hands: dict[int, dict[str, int]],
                          seed: int) -> dict[str, Any]:
    '''Attach unique physical identities to a sampled kind-level hidden world.'''
    from .agents.probability.agent import visible_unseen_counts

    inventory = [card_from_info(value) for value in obs.get('physical_inventory', ())]
    if not inventory:
        raise ValueError('v0.3 observation is missing physical_inventory')
    by_id = {card.card_id: card for card in inventory}
    if len(by_id) != len(inventory):
        raise ValueError('physical inventory contains duplicate card IDs')

    visible_info = list(obs.get('hand_details', ()))
    visible_info += list(obs.get('discard_details', ()))
    visible_info += list(obs.get('resolving_details', ()))
    visible_info += list(obs.get('public_pool_details', ()))
    visible_info += [info for area in obs.get('judgment_areas', {}).values() for info in area]
    for player in obs['players']:
        visible_info += [info for info in player.get('equipment_details', {}).values() if info]
    visible_ids = [info['card_id'] for info in visible_info]
    if len(visible_ids) != len(set(visible_ids)):
        raise ValueError('the observation places one physical card in multiple public zones')
    if any(card_id not in by_id for card_id in visible_ids):
        raise ValueError('a visible physical card is absent from the inventory')

    available = {card_id: card for card_id, card in by_id.items() if card_id not in set(visible_ids)}
    expected = Counter(visible_unseen_counts(obs))
    if Counter(str(card) for card in available.values()) != expected:
        raise ValueError('physical inventory and visible kind-level card counts disagree')

    log, viewer = obs.get('log', []), obs['viewer']
    known = _known_acquisitions(log, viewer)
    rng = random.Random(seed)
    order_rng = random.Random(seed ^ 0x0D3A)
    pool_by_kind: dict[str, list[PhysicalCard]] = {}
    for card in available.values():
        pool_by_kind.setdefault(card.kind, []).append(card)
    for cards in pool_by_kind.values():
        rng.shuffle(cards)

    fixed: dict[int, dict[int, PhysicalCard]] = {}
    for seat, known_cards in known.items():
        allocation = Counter(sampled_hands.get(seat, {}))
        fixed[seat] = {}
        for card_id, (index, known_card) in known_cards.items():
            # Exact history evidence may become stale after hidden steals.
            # Preserve it only if it agrees with the kind-level posterior.
            if allocation[known_card.kind] <= 0:
                continue
            actual = available.get(card_id)
            if actual is None or actual.kind != known_card.kind:
                continue
            available.pop(card_id)
            pool_by_kind[actual.kind].remove(actual)
            fixed[seat][index] = actual
            allocation[actual.kind] -= 1

    hands: dict[int, list[PhysicalCard]] = {}
    for player in obs['players']:
        seat = player['seat']
        if seat == obs['viewer']:
            hands[seat] = [card_from_info(info) for info in obs['hand_details']]
            continue
        allocation = Counter(sampled_hands.get(seat, {}))
        known_slots = fixed.get(seat, {})
        held = []
        for card in known_slots.values():
            allocation[card.kind] -= 1
        if any(count < 0 for count in allocation.values()):
            raise ValueError('sampled hand omits a history-known physical card')
        for kind, count in allocation.items():
            cards = pool_by_kind.get(kind, [])
            if count > len(cards):
                raise ValueError('sampled physical hand exceeds the available card identities')
            held.extend(cards[:count])
            del cards[:count]
        if len(held) + len(known_slots) != player['hand_count']:
            raise ValueError('sampled physical hand size mismatch')
        hands[seat] = _sample_hand_order(held, known_slots, log, seat, viewer, order_rng)

    def zone(values):
        return [card_from_info(value) for value in values]

    equipment = {
        player['seat']: {
            slot: card_from_info(info) if info else None
            for slot, info in player.get('equipment_details', {}).items()
        }
        for player in obs['players']
    }
    judgments = {
        int(seat): zone(values) for seat, values in obs.get('judgment_areas', {}).items()
    }
    deck = [card for cards in pool_by_kind.values() for card in cards]
    rng.shuffle(deck)
    return {
        'inventory': inventory,
        'hands': hands,
        'deck': deck,
        'discard_pile': zone(obs.get('discard_details', ())),
        'resolving': zone(obs.get('resolving_details', ())),
        'public_pool': zone(obs.get('public_pool_details', ())),
        'equipment': equipment,
        'judgment_areas': judgments,
    }


class PhysicalGame(ExpandedGame):
    '''ExpandedGame plus physical cards and automatic judgment resolution.'''

    def __init__(self, seed=None, ruleset='v0.3'):
        super().__init__(seed, ruleset)

    @staticmethod
    def _new_player(seat: int) -> dict[str, Any]:
        player = Game._new_player(seat)
        player['judgment_area'] = []
        return player

    def _make_deck(self) -> list[PhysicalCard]:
        self.physical_inventory = build_physical_deck(self.card_counts)
        return list(self.physical_inventory)

    def _event(self, kind: str, public: bool = True,
               visible_to: list[int] | None = None, **data: Any) -> None:
        if not getattr(self, 'record_log', True):
            return
        before = len(self.log)
        super()._event(kind, public=public, visible_to=visible_to, **data)
        if len(self.log) == before:
            return
        event = self.log[-1]
        if isinstance(event.get('card'), PhysicalCard):
            physical = event['card']
            event['card_info'] = card_info(physical)
            event['card'] = physical.kind
        if isinstance(event.get('revealed'), list):
            revealed = event['revealed']
            event['revealed_details'] = [card_info(card) for card in revealed]
            event['revealed'] = [card_kind(card) for card in revealed]
        if isinstance(event.get('cards'), list) and event['cards'] and isinstance(event['cards'][0], PhysicalCard):
            cards = event['cards']
            event['cards_details'] = [card_info(card) for card in cards]
            event['cards'] = [card_kind(card) for card in cards]
        if kind == 'discard':
            count = len(event.get('cards', ()))
            event['card_details'] = [card_info(card) for card in self.discard_pile[-count:]] if count else []
        if kind == 'grace_reveal':
            event.setdefault('cards_details', [card_info(card) for card in event.get('cards', ())])
        def serializable(value):
            if isinstance(value, PhysicalCard):
                return value.kind
            if isinstance(value, list):
                return [serializable(item) for item in value]
            if isinstance(value, tuple):
                return [serializable(item) for item in value]
            if isinstance(value, dict):
                return {key: serializable(item) for key, item in value.items()}
            return value
        self.log[-1] = serializable(event)

    def reset(self, seed=None):
        self.skip_draw = False
        self.skip_play = False
        self._turn_context: dict[str, Any] | None = None
        super().reset(seed)
        return self.observe(self.current)

    def _begin_turn(self, seat: int, first_turn: bool = False) -> None:
        self.current = seat
        self.turn_count += 1
        self.active_uses = 0
        self.kills_used = 0
        self.skip_draw = False
        self.skip_play = False
        self.phase = 'judgment'
        self._turn_context = {
            'seat': seat,
            'first_turn': first_turn,
            'waiting_for_rescue': False,
        }
        self._resolve_turn_judgments()

    def _take_judgment_card(self) -> PhysicalCard | None:
        if not self.deck and self.discard_pile:
            self.deck, self.discard_pile = self.discard_pile, []
            self.rng.shuffle(self.deck)
            self._event('reshuffle')
        if not self.deck:
            return None
        return self.deck.pop()

    def _finish_turn_start(self) -> None:
        context = self._turn_context
        if context is None or self.terminal:
            return
        seat = context['seat']
        if not self._alive(seat):
            self._turn_context = None
            self.current = seat
            self._end_turn()
            return
        self._turn_context = None
        requested = 1 if context['first_turn'] else 2
        drawn = 0 if self.skip_draw else requested
        if self.skip_draw:
            self._event('draw_skipped', seat=seat, reason='supply_shortage')
        else:
            before = len(self.players[seat]['hand'])
            self._draw_cards(seat, requested)
            drawn = len(self.players[seat]['hand']) - before
        self._event('turn_start', seat=seat, turn=self.turn_count, drawn=drawn,
                    draw_skipped=self.skip_draw, play_skipped=self.skip_play)
        self.phase = DISCARD if self.skip_play else PLAY

    def _resolve_turn_judgments(self) -> None:
        context = self._turn_context
        if context is None or self.terminal:
            return
        seat = context['seat']
        area = self.players[seat]['judgment_area']
        while area and self._alive(seat) and not context['waiting_for_rescue']:
            delayed = area.pop(0)
            judgment = self._take_judgment_card()
            if judgment is None:
                area.insert(0, delayed)
                self._event('judgment_unresolved', seat=seat,
                            delayed_card=str(delayed))
                break

            self.discard_pile.append(judgment)
            delayed_kind = card_kind(delayed)
            passed = False
            if delayed_kind == 'indulgence':
                passed = judgment.suit == 'heart'
                if not passed:
                    self.skip_play = True
            elif delayed_kind == 'supply_shortage':
                passed = judgment.suit == 'club'
                if not passed:
                    self.skip_draw = True
            elif delayed_kind == 'lightning':
                passed = not (judgment.suit == 'spade' and 2 <= judgment.rank <= 9)

            self._event(
                'judgment',
                seat=seat,
                delayed_card=delayed_kind,
                delayed_card_info=card_info(delayed),
                judgment_card=judgment.kind,
                judgment_card_info=card_info(judgment),
                passed=passed,
                hit=(delayed_kind == 'lightning' and not passed),
            )

            if delayed_kind != 'lightning':
                self.discard_pile.append(delayed)
                continue
            if passed:
                next_seat = next((self.players[(seat + offset) % 4]['seat']
                                  for offset in range(1, 4)
                                  if self._alive((seat + offset) % 4)), None)
                if next_seat is not None:
                    self.players[next_seat]['judgment_area'].append(delayed)
                    self._event('lightning_move', source=seat, target=next_seat,
                                card=delayed_kind, card_info=card_info(delayed))
                else:
                    self.discard_pile.append(delayed)
                continue

            self.discard_pile.append(delayed)
            self._kill_attacker = seat
            self.players[seat]['hp'] -= 3
            self._event('damage', source='lightning', target=seat, amount=3,
                        hp=self.players[seat]['hp'])
            if self.players[seat]['hp'] <= 0:
                context['waiting_for_rescue'] = True
                self._start_dying(seat, seat)
                return
        self._finish_turn_start()

    def _finish_kill(self) -> None:
        if self._turn_context is not None and self._turn_context.get('waiting_for_rescue'):
            self._finish_resolving()
            self.pending = None
            self._check_winner()
            context = self._turn_context
            if self.terminal:
                return
            if not self._alive(context['seat']):
                self._turn_context = None
                self.current = context['seat']
                self._end_turn()
                return
            context['waiting_for_rescue'] = False
            self.current = context['seat']
            self.phase = 'judgment'
            self._resolve_turn_judgments()
            return
        super()._finish_kill()

    def _kill_player(self, seat: int) -> None:
        player = self.players[seat]
        revealed = list(player['hand'])
        judgment = list(player['judgment_area'])
        player['judgment_area'].clear()
        super()._kill_player(seat)
        for event in reversed(self.log):
            if event.get('kind') == 'death' and event.get('seat') == seat:
                event['revealed_details'] = [card_info(card) for card in revealed]
                break
        if judgment:
            self.discard_pile.extend(judgment)
            self._event('judgment_discarded_on_death', seat=seat,
                        cards=[card_info(card) for card in judgment])

    def legal_actions(self, seat=None) -> list[dict[str, Any]]:
        seat = self.current if seat is None else seat
        actions = super().legal_actions(seat)
        if self.terminal or seat != self.current or self.phase != PLAY:
            return actions
        if self.active_uses >= 10:
            return actions
        hand = card_kind_counts(self.players[seat]['hand'])
        me = self.players[seat]
        added: list[dict[str, Any]] = []
        if hand['indulgence']:
            added.extend({'type': 'use_indulgence', 'target': p['seat']}
                         for p in self.players
                         if p['alive'] and p['team'] != me['team']
                         and not any(card_kind(card) == 'indulgence' for card in p['judgment_area']))
        if hand['supply_shortage']:
            added.extend({'type': 'use_supply_shortage', 'target': p['seat']}
                         for p in self.players
                         if p['alive'] and p['team'] != me['team']
                         and self.distance(seat, p['seat']) <= 1
                         and not any(card_kind(card) == 'supply_shortage' for card in p['judgment_area']))
        if hand['lightning'] and not any(
                card_kind(card) == 'lightning' for card in me['judgment_area']):
            added.append({'type': 'use_lightning'})
        if actions and actions[-1]['type'] == 'end_play':
            return actions[:-1] + added + actions[-1:]
        return actions + added

    def _place_delayed_card(self, seat: int, card: str, target: int) -> None:
        self._consume_hand_card(seat, card)
        self.active_uses += 1
        physical = self.resolving.pop()
        self.players[target]['judgment_area'].append(physical)
        self._event('delay_place', source=seat, target=target, card=card,
                    card_info=card_info(physical))

    def step(self, action: dict[str, Any], return_obs: bool = True) -> dict[str, Any] | None:
        if action.get('type') in {'use_indulgence', 'use_supply_shortage', 'use_lightning'}:
            if action not in self.legal_actions():
                raise IllegalAction(f'Illegal action for phase {self.phase}: {action}')
            seat = self.current
            kind = action['type'][4:]
            target = seat if kind == 'lightning' else action['target']
            self._place_delayed_card(seat, kind, target)
            self._finish_resolving()
            self._advance_automatic()
            if not return_obs:
                return None
            return self.observe(self.current) if not self.terminal else {
                'terminal': True, 'winner': self.winner,
                'turn_count': self.turn_count,
            }
        return super().step(action, return_obs=return_obs)

    def clone(self, include_log: bool = True) -> 'PhysicalGame':
        copy_game = super().clone(include_log=include_log)
        for src, dst in zip(self.players, copy_game.players):
            dst['judgment_area'] = list(src['judgment_area'])
        copy_game.physical_inventory = self.physical_inventory
        copy_game.skip_draw = self.skip_draw
        copy_game.skip_play = self.skip_play
        copy_game._turn_context = dict(self._turn_context) if self._turn_context is not None else None
        return copy_game

    def full_state(self) -> dict[str, Any]:
        return {
            **super().full_state(),
            'skip_draw': self.skip_draw,
            'skip_play': self.skip_play,
            'turn_context': self._turn_context,
        }

    def card_conservation(self) -> Counter:
        cards = list(self.deck) + list(self.discard_pile) + list(self.resolving)
        cards.extend(self.public_pool)
        for player in self.players:
            cards.extend(player['hand'])
            cards.extend(card for card in player['equipment'].values() if card)
            cards.extend(player['judgment_area'])
        counts = Counter(card.kind for card in cards)
        if len({card.card_id for card in cards}) != len(cards):
            raise ValueError('a physical card occupies more than one zone')
        if set(card.card_id for card in cards) != {card.card_id for card in self.physical_inventory}:
            raise ValueError('physical card conservation failed')
        return counts

    def _draw_cards(self, seat: int, amount: int) -> None:
        before = len(self.players[seat]['hand'])
        super()._draw_cards(seat, amount)
        for card in self.players[seat]['hand'][before:]:
            self._event('draw_identity', public=False, visible_to=[seat],
                        seat=seat, card_info=card_info(card))

    def observe(self, seat: int, include_details: bool = True,
                legal_actions: list[dict[str, Any]] | None = None) -> dict[str, Any]:
        obs = super().observe(seat, legal_actions=legal_actions)
        for player, public in zip(self.players, obs['players']):
            public['hand'] = ([card.kind for card in player['hand']]
                              if player['seat'] == seat else None)
            public['equipment'] = {
                slot: card.kind if card is not None else None
                for slot, card in player['equipment'].items()
            }
            public['judgment_area'] = [dict(card._info) for card in player['judgment_area']]
            if include_details:
                public['equipment_details'] = {
                    slot: dict(card._info) if card is not None else None
                    for slot, card in player['equipment'].items()
                }
        obs['judgment_areas'] = {
            str(player['seat']): [dict(card._info) for card in player['judgment_area']]
            for player in self.players
        }
        obs['discard_pile'] = [card.kind for card in self.discard_pile]
        obs['resolving'] = [card.kind for card in self.resolving]
        obs['public_pool'] = [card.kind for card in self.public_pool]
        if include_details:
            obs['hand_details'] = [dict(card._info) for card in self.players[seat]['hand']]
            obs['discard_details'] = [dict(card._info) for card in self.discard_pile]
            obs['resolving_details'] = [dict(card._info) for card in self.resolving]
            obs['public_pool_details'] = [dict(card._info) for card in self.public_pool]
            obs['physical_inventory'] = [dict(card._info) for card in self.physical_inventory]
        obs['turn_context'] = self._turn_context.copy() if self._turn_context else None
        obs['skip_draw'] = self.skip_draw
        obs['skip_play'] = self.skip_play
        return obs

