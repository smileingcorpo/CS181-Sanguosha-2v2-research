"""Joint posterior samples for v0.3 physical cards.

Each sample allocates one consistent, without-replacement physical-card world to
opponents' hands and the draw pile. The acting player's actual private hand and
publicly located cards are fixed from its legal observation. No simulator true
state or hidden hand is accepted by this module.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import random
from typing import Any

from .belief_sampling import sample_hidden_hands
from .behavioral_beliefs import deductive_slot_caps, sample_hidden_hands_deductive
from .private_card_knowledge import known_cards_by_seat
from sgs2v2.agents.probability.agent import visible_unseen_counts
from sgs2v2.physical import sample_physical_world


@dataclass(frozen=True)
class PhysicalBeliefSummary:
    samples: int
    seed: int
    hand_samples: tuple[dict[int, dict[str, int]], ...]
    card_presence: dict[int, dict[str, float]]
    joint_presence: dict[int, dict[str, dict[str, float]]]
    team_rescue: dict[int, float]
    all_others_have: dict[str, float]
    duel_source_win: dict[int, float]
    judgment_top: dict[str, float]


def sample_physical_beliefs(obs: dict[str, Any], samples: int = 128,
                            seed: int = 1, deductive: bool = False) -> PhysicalBeliefSummary:
    """Estimate marginal and joint hidden-card/judgment events from legal info.

    Physical identities are assigned without replacement, so card types, suits,
    ranks, opponent hands and the remaining deck remain mutually consistent in
each posterior draw. ``judgment_top`` describes the next card drawn from the
current posterior deck; future draws after intervening turns are not forecast.
    """
    if obs.get('ruleset') != 'v0.3':
        raise ValueError('Physical beliefs require ruleset v0.3')
    if samples < 1 or seed < 0:
        raise ValueError('samples must be positive and seed nonnegative')

    unseen = visible_unseen_counts(obs)
    hand_sizes = {p['seat']: p['hand_count'] for p in obs['players']
                  if p['alive'] and p['seat'] != obs['viewer']}
    known = known_cards_by_seat(obs.get('log', []), obs['viewer'])
    if deductive:
        caps = deductive_slot_caps(obs.get('log', []), obs['viewer'], tuple(obs.get('card_counts', ())))
        sampled_hands = sample_hidden_hands_deductive(
            unseen, hand_sizes, known, caps, samples=samples, seed=seed
        )
    else:
        sampled_hands = sample_hidden_hands(unseen, hand_sizes, known,
                                            samples=samples, seed=seed)
    hand_samples = tuple(
        {seat: dict(Counter(cards)) for seat, cards in hands.items()}
        for hands in sampled_hands
    )

    seats = tuple(hand_sizes)
    kinds = tuple(obs.get('card_counts', {}))
    presence_hits = {seat: Counter() for seat in seats}
    pair_hits = {seat: Counter() for seat in seats}
    rescue_hits = Counter()
    all_response_hits = Counter()
    duel_win_hits = Counter()
    judgment_hits = Counter()
    world_rng = random.Random(seed ^ 0x6D2B79F5)

    for index, hands in enumerate(sampled_hands):
        world = sample_physical_world(obs, hands, world_rng.randrange(1 << 63))
        if len(world['deck']) != obs['deck_count']:
            raise ValueError('posterior deck size does not match the legal observation')
        held_sets = {}
        for seat in seats:
            held = Counter(hands.get(seat, {}))
            held_sets[seat] = {kind for kind, count in held.items() if count > 0}
            presence_hits[seat].update(held_sets[seat])
            for first in held_sets[seat]:
                for other in held_sets[seat]:
                    if other != first:
                        pair_hits[seat][(first, other)] += 1

        for player in obs['players']:
            if not player['alive']:
                continue
            team = player['team']
            has_peach = any(
                (seat == obs['viewer'] and team == obs['team'] and
                 Counter(obs['players'][seat]['hand'] or ())['peach'] > 0) or
                (seat in held_sets and obs['players'][seat]['team'] == team and
                 'peach' in held_sets[seat])
                for seat in [p['seat'] for p in obs['players'] if p['alive']]
            )
            rescue_hits[player['seat']] += int(has_peach)

        live_others = [p for p in obs['players'] if p['alive'] and p['seat'] != obs['viewer']]
        for response in ('kill', 'dodge'):
            all_response_hits[response] += int(bool(live_others) and all(
                (p['seat'] == obs['viewer'] and Counter(obs['players'][p['seat']]['hand'] or ())[response] > 0)
                or (p['seat'] in held_sets and response in held_sets[p['seat']])
                for p in live_others
            ))

        # In this custom ruleset Duel starts with the target. The baseline
        # response model assumes a player holding Kill spends it when required.
        source = obs['viewer']
        source_kills = Counter(obs['players'][source]['hand'] or ())['kill']
        for target in live_others:
            target_seat = target['seat']
            target_kills = Counter(hands.get(target_seat, {}))['kill']
            left, right = target_kills, source_kills
            responder = 'target'
            while True:
                available = left if responder == 'target' else right
                if available <= 0:
                    duel_win_hits[target_seat] += int(responder == 'target')
                    break
                if responder == 'target':
                    left -= 1
                    responder = 'source'
                else:
                    right -= 1
                    responder = 'target'

        deck = world['deck']
        if deck:
            top = deck[-1]
        elif world['discard_pile']:
            # The engine shuffles the public discard pile back before judging.
            top = world_rng.choice(world['discard_pile'])
        else:
            top = None
        if top is not None:
            judgment_hits['heart'] += int(top.suit == 'heart')
            judgment_hits['club'] += int(top.suit == 'club')
            judgment_hits['lightning_hit'] += int(top.suit == 'spade' and 2 <= top.rank <= 9)
            judgment_hits[f'suit:{top.suit}'] += 1
            judgment_hits[f'rank:{top.rank}'] += 1
        else:
            judgment_hits['empty'] += 1

    denom = float(samples)
    return PhysicalBeliefSummary(
        samples=samples,
        seed=seed,
        hand_samples=hand_samples,
        card_presence={seat: {kind: presence_hits[seat][kind] / denom for kind in kinds}
                       for seat in seats},
        joint_presence={seat: {first: {second: pair_hits[seat][(first, second)] / denom
                                      for second in kinds if second != first}
                               for first in kinds}
                        for seat in seats},
        team_rescue={p['seat']: rescue_hits[p['seat']] / denom for p in obs['players']},
        all_others_have={kind: all_response_hits[kind] / denom for kind in ('kill', 'dodge')},
        duel_source_win={seat: duel_win_hits[seat] / denom for seat in seats},
        judgment_top={kind: count / denom for kind, count in judgment_hits.items()},
    )
