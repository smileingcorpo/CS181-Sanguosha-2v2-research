"""Versioned observation-only Actor features and separate training-only features."""
from collections import Counter
import numpy as np
from sgs2v2.engine import CARD_COUNTS
from sgs2v2.inference.private_card_knowledge import known_cards_by_seat
from sgs2v2.agents.probability.agent import _distance

FEATURE_VERSION = 1
CARDS = tuple(CARD_COUNTS)
PHASES = ('play', 'discard', 'respond_dodge', 'dying_self', 'dying_ally')
ACTION_TYPES = ('use_kill', 'use_peach', 'use_draw2', 'use_dismantle', 'use_steal',
                'equip', 'end_play', 'discard', 'play_dodge', 'play_rescue_peach', 'pass')
CHOICES = ('random_hand', 'weapon', 'offensive_horse', 'defensive_horse')
SLOTS = ('weapon', 'offensive_horse', 'defensive_horse')
OBS_DIM = 157
CRITIC_DIM = OBS_DIM + 4 * len(CARDS)
ACTION_DIM = len(ACTION_TYPES) + 4 + len(CHOICES) + 2 * len(CARDS)


def onehot(value, choices):
    return [float(value == x) for x in choices]


def counts(cards):
    c = Counter(cards or ())
    return [c[card] / 8.0 for card in CARDS]


def encode_observation(obs):
    """Even a debug observation containing other hands cannot expose them here."""
    if obs.get('ruleset', 'v0.1') != 'v0.1':
        raise ValueError('Feature v1/legacy checkpoints require ruleset v0.1; retrain v2 for expanded cards')
    viewer = obs['viewer']
    known = known_cards_by_seat(obs.get('log', []), viewer)
    result = [obs['turn_count'] / 200., obs['active_uses'] / 10.,
              float(obs['kills_used']), obs['deck_count'] / 64.]
    result += onehot(obs['phase'], PHASES) + onehot(viewer, range(4))
    result += onehot(obs['current_player'], range(4)) + onehot(obs['team'], range(2))
    result += counts(obs['discard_pile'])
    for p in obs['players']:
        seat = p['seat']
        result += [p['hp'] / 4., float(p['alive']), p['hand_count'] / 16.,
                   float(seat == viewer), float(p['team'] == obs['team']),
                   float(seat == obs['current_player'])]
        result += [float(p['equipment'][s] is not None) for s in SLOTS]
        result += counts(p['hand'] if seat == viewer else ())
        result += [known.get(seat, {}).get(c, 0) / 8. for c in CARDS]
        distance = _distance(obs, viewer, seat) if seat != viewer and p['alive'] else 0
        result += [distance / 4., (2. if p['equipment']['weapon'] else 1.) / 4.]
    pending = obs.get('pending') or {}
    for role in ('attacker', 'target', 'victim'):
        result += onehot(pending.get(role), range(4))
    result += [float(pending.get('self_passed', False))]
    array = np.asarray(result, dtype=np.float32)
    assert array.shape == (OBS_DIM,), array.shape
    return array


def encode_critic(game, obs, mode='centralized', actor_features=None):
    if mode not in ('centralized', 'local'):
        raise ValueError('Unknown critic information mode')
    local = encode_observation(obs) if actor_features is None else actor_features
    # Same input dimension/architecture for the information ablation.
    # Neither deck order nor future RNG state is ever encoded.
    private = [x for p in game.players for x in counts(p['hand'])] if mode == 'centralized' else [0.] * 36
    return np.concatenate((local, np.asarray(private, dtype=np.float32)))


def encode_action(action):
    if action['type'] not in ACTION_TYPES:
        raise ValueError('Action codec must be updated for new card rules')
    result = onehot(action['type'], ACTION_TYPES) + onehot(action.get('target'), range(4))
    result += onehot(action.get('choice'), CHOICES)
    result += onehot(action.get('card'), CARDS)
    result += counts(action.get('cards', ()))
    return np.asarray(result, dtype=np.float32)


def encode_actions(obs):
    if not obs['legal_actions']:
        raise ValueError('No legal actions')
    return np.stack([encode_action(a) for a in obs['legal_actions']])


def codec_for_version(version=1):
    if version == 1:
        import sys
        return sys.modules[__name__]
    if version == 2:
        from . import features_v2
        return features_v2
    if version == 3:
        from . import features_v3
        return features_v3
    if version == 4:
        from . import features_target
        return features_target
    raise ValueError(f'Unsupported feature version: {version}')


_DEFAULT_CODEC = {'v0.1': 1, 'v0.2': 2, 'v0.3': 3}


def ruleset_for_version(version):
    if version == 4:
        return 'v0.3'
    for ruleset, default in _DEFAULT_CODEC.items():
        if default == version:
            return ruleset
    raise ValueError(f'Unsupported feature version: {version}')


def codec_for_ruleset(ruleset='v0.1', feature_version=None):
    if ruleset not in _DEFAULT_CODEC:
        raise ValueError(f'Unknown ruleset: {ruleset}')
    version = _DEFAULT_CODEC[ruleset] if feature_version is None else feature_version
    if ruleset_for_version(version) != ruleset:
        raise ValueError('Feature version/ruleset mismatch')
    return codec_for_version(version)
