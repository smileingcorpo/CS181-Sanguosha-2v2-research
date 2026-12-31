"""v0.3 MAPPO with an explicit, observation-only target block per action."""
import numpy as np

from sgs2v2.agents.probability.agent import _distance
from . import features_v3 as base

FEATURE_VERSION = 4  # Actor codec version, not a new ruleset.
OBS_DIM = base.OBS_DIM
CRITIC_DIM = base.CRITIC_DIM
DELAYS = ('indulgence', 'supply_shortage', 'lightning')
TARGET_DIM = 6 + len(base.SLOTS) + len(DELAYS)
ACTION_DIM = base.ACTION_DIM + TARGET_DIM
encode_observation = base.encode_observation
encode_critic = base.encode_critic


def target_features(obs, action):
    """All features here are already public. No implied target is guessed."""
    target = action.get('target')
    if target is None:
        return [0.] * TARGET_DIM
    player = obs['players'][target]
    viewer = obs['viewer']
    distance = _distance(obs, viewer, target) if target != viewer and player['alive'] else 0
    delayed = {card['kind'] for card in player.get('judgment_area', ())}
    return [1., float(target == viewer), float(player['team'] != obs['team']),
            player['hp']/4., player['hand_count']/16., distance/4.,
            *[float(player['equipment'][slot] is not None) for slot in base.SLOTS],
            *[float(kind in delayed) for kind in DELAYS]]


def encode_actions(obs):
    original = base.encode_actions(obs)
    targets = np.asarray([target_features(obs, a) for a in obs['legal_actions']], dtype=np.float32)
    return np.concatenate((original, targets), axis=1)
