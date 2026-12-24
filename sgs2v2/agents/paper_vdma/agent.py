"""Observation-only recurrent deployment; one instance per seat per game."""
import numpy as np
import torch
from sgs2v2.agents.mappo.features import codec_for_version
from .networks import VERSION, RecurrentActor, actor_distribution


class PaperVDMAAgent:
    def __init__(self, checkpoint=None, *, actor=None):
        if (checkpoint is None) == (actor is None):
            raise ValueError('Provide exactly one checkpoint or actor')
        if checkpoint is not None:
            payload = torch.load(checkpoint, map_location='cpu', weights_only=True)
            if payload['paper_version'] != VERSION or payload['feature_version'] not in (1, 2, 3):
                raise ValueError('Incompatible features/paper adapter')
            expected_ruleset = {1: 'v0.1', 2: 'v0.2', 3: 'v0.3'}[payload['feature_version']]
            if payload.get('ruleset', expected_ruleset) != expected_ruleset:
                raise ValueError('Checkpoint ruleset/feature version mismatch')
            self.actor = RecurrentActor(payload['hidden'], payload['feature_version'])
            self.actor.load_state_dict(payload['actor'])
            self.metadata = {k: v for k, v in payload.items() if k != 'actor'}
        else:
            self.actor = actor
            self.metadata = {}
        self.codec = codec_for_version(self.actor.feature_version)
        self.actor.eval()
        self.reset()

    def reset(self):
        self.viewer = None
        self.memory = torch.zeros(self.actor.hidden, device=next(self.actor.parameters()).device)
        self.previous = np.zeros(self.codec.ACTION_DIM, dtype=np.float32)

    @torch.no_grad()
    def choose_action(self, obs):
        if self.viewer is not None and self.viewer != obs['viewer']:
            raise ValueError('Recurrent private memory must not be shared across seats')
        self.viewer = obs['viewer']
        d, memory = actor_distribution(self.actor, [self.codec.encode_observation(obs)], [self.previous],
                                      [self.memory], [self.codec.encode_actions(obs)])
        index = int(d.logits.argmax(-1).item())
        action = obs['legal_actions'][index]
        self.memory = memory[0]
        self.previous = self.codec.encode_action(action)
        return action
