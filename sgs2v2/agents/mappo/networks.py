"""Independent shared Actor and centralized V critic; ragged legal-action masking."""
import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical
from .features import OBS_DIM, CRITIC_DIM, ACTION_DIM, codec_for_version


class Actor(nn.Module):
    def __init__(self, hidden=128, feature_version=1):
        super().__init__()
        self.feature_version = feature_version
        codec = codec_for_version(feature_version)
        OBS_DIM, ACTION_DIM = codec.OBS_DIM, codec.ACTION_DIM
        self.encoder = nn.Sequential(nn.Linear(OBS_DIM, hidden), nn.Tanh(), nn.Linear(hidden, hidden), nn.Tanh())
        self.scorer = nn.Sequential(nn.Linear(hidden + ACTION_DIM, hidden), nn.Tanh(), nn.Linear(hidden, 1))
        nn.init.orthogonal_(self.scorer[-1].weight, gain=.01)
        nn.init.zeros_(self.scorer[-1].bias)

    def forward(self, observations, actions, mask):
        state = self.encoder(observations).unsqueeze(1).expand(-1, actions.shape[1], -1)
        logits = self.scorer(torch.cat((state, actions), dim=-1)).squeeze(-1)
        return logits.masked_fill(~mask, torch.finfo(logits.dtype).min)


def training_actor(hidden, feature_version):
    """Match v3 initialization and RNG for the v4 target-context ablation."""
    if feature_version != 4:
        return Actor(hidden, feature_version)
    baseline = Actor(hidden, 3)
    with torch.random.fork_rng(devices=[]):
        extended = Actor(hidden, feature_version)
    weights = baseline.state_dict()
    key = 'scorer.0.weight'
    padded = torch.zeros_like(extended.scorer[0].weight)
    padded[:, :weights[key].shape[1]] = weights[key]
    weights[key] = padded
    extended.load_state_dict(weights)
    return extended


class Critic(nn.Module):
    def __init__(self, hidden=128, feature_version=1):
        super().__init__()
        codec = codec_for_version(feature_version)
        self.net = nn.Sequential(nn.Linear(codec.CRITIC_DIM, hidden), nn.Tanh(), nn.Linear(hidden, hidden), nn.Tanh(), nn.Linear(hidden, 1))

    def forward(self, states):
        return self.net(states).squeeze(-1)


def batch_inputs(observations, action_arrays, device='cpu'):
    size = max(len(a) for a in action_arrays)
    padded = np.zeros((len(observations), size, action_arrays[0].shape[-1]), dtype=np.float32)
    mask = np.zeros((len(observations), size), dtype=bool)
    for i, actions in enumerate(action_arrays):
        padded[i, :len(actions)] = actions
        mask[i, :len(actions)] = True
    return (torch.as_tensor(np.stack(observations), device=device),
            torch.as_tensor(padded, device=device), torch.as_tensor(mask, device=device))


def distribution(actor, observations, action_arrays, device='cpu'):
    return Categorical(logits=actor(*batch_inputs(observations, action_arrays, device)))
