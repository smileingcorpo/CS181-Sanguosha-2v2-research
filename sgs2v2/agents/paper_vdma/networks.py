"""SGS-VDMA core adaptation, not a claimed full paper reproduction.

The published thesis specifies shared recurrent actors, shared local V modules,
and a state-conditioned monotonic mixer. Hidden widths and mixer details below
are explicit implementation choices, not parameters recovered from author code.
"""
import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical
from torch.nn import functional as F
from sgs2v2.agents.mappo.features import OBS_DIM, ACTION_DIM, CRITIC_DIM, codec_for_version
from sgs2v2.agents.mappo.networks import batch_inputs

VERSION = 1
LOCAL_DIM = OBS_DIM + ACTION_DIM + 4


class RecurrentActor(nn.Module):
    def __init__(self, hidden=64, feature_version=1):
        super().__init__()
        self.hidden = hidden
        self.feature_version = feature_version
        codec = codec_for_version(feature_version)
        action_dim = codec.ACTION_DIM
        self.encoder = nn.Linear(codec.OBS_DIM + action_dim, hidden)
        self.gru = nn.GRUCell(hidden, hidden)
        self.scorer = nn.Sequential(nn.Linear(hidden + action_dim, hidden), nn.Tanh(), nn.Linear(hidden, 1))
        nn.init.orthogonal_(self.scorer[-1].weight, gain=.01)
        nn.init.zeros_(self.scorer[-1].bias)

    def forward(self, observations, previous, memory, actions, mask):
        memory = self.gru(torch.tanh(self.encoder(torch.cat((observations, previous), -1))), memory)
        repeated = memory[:, None, :].expand(-1, actions.shape[1], -1)
        logits = self.scorer(torch.cat((repeated, actions), -1)).squeeze(-1)
        return logits.masked_fill(~mask, torch.finfo(logits.dtype).min), memory


def actor_distribution(actor, observations, previous, memories, actions):
    device = next(actor.parameters()).device
    obs, acts, mask = batch_inputs(observations, actions, device)
    prev = torch.as_tensor(np.stack(previous), device=device)
    memory = torch.stack(memories)
    logits, memory = actor(obs, prev, memory, acts, mask)
    return Categorical(logits=logits), memory


class MonotonicCritic(nn.Module):
    def __init__(self, hidden=64, mix_hidden=32, feature_version=1):
        super().__init__()
        codec = codec_for_version(feature_version)
        local_dim = codec.OBS_DIM + codec.ACTION_DIM + 4
        state_dim = codec.CRITIC_DIM
        self.mix_hidden = mix_hidden
        self.local = nn.Sequential(nn.Linear(local_dim, hidden), nn.Tanh(), nn.Linear(hidden, 1))
        self.weight1 = nn.Linear(state_dim, 2 * mix_hidden)
        self.bias1 = nn.Linear(state_dim, mix_hidden)
        self.weight2 = nn.Linear(state_dim, mix_hidden)
        self.bias2 = nn.Sequential(nn.Linear(state_dim, mix_hidden), nn.Tanh(), nn.Linear(mix_hidden, 1))

    def mix(self, values, states):
        # Positive weights + increasing ELU guarantee dVtot/dVi > 0 at fixed state.
        w1 = F.softplus(self.weight1(states)).reshape(-1, 2, self.mix_hidden) / 2.
        w2 = F.softplus(self.weight2(states)) / self.mix_hidden
        hidden = F.elu(torch.bmm(values[:, None, :], w1).squeeze(1) + self.bias1(states))
        return (hidden * w2).sum(-1) + self.bias2(states).squeeze(-1)

    def forward(self, local, states, alive):
        values = self.local(local).squeeze(-1) * alive
        return self.mix(values, states)


class CentralCritic(nn.Module):
    """Matched recurrent-AC control: same inputs, unfactorized value network."""
    def __init__(self, hidden=64, mix_hidden=32, feature_version=1):
        super().__init__()
        codec = codec_for_version(feature_version)
        local_dim = codec.OBS_DIM + codec.ACTION_DIM + 4
        state_dim = codec.CRITIC_DIM
        self.net = nn.Sequential(nn.Linear(2 * local_dim + state_dim + 2, hidden), nn.Tanh(),
                                 nn.Linear(hidden, hidden), nn.Tanh(), nn.Linear(hidden, 1))

    def forward(self, local, states, alive):
        return self.net(torch.cat((local.flatten(1), states, alive), -1)).squeeze(-1)


def make_critic(mode, hidden=64, mix_hidden=32, feature_version=1):
    if mode == 'vdma_core':
        return MonotonicCritic(hidden, mix_hidden, feature_version)
    if mode == 'recurrent_ac':
        return CentralCritic(hidden, mix_hidden, feature_version)
    raise ValueError('Unknown paper comparison mode: ' + mode)
