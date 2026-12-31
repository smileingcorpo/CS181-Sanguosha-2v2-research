"""Deployable observation-only actor. Does not construct or call a Critic."""
import torch
from .features import codec_for_version, ruleset_for_version
from .networks import Actor, distribution


class MAPPOAgent:
    def __init__(self, checkpoint, deterministic=True, device='cpu'):
        payload = torch.load(checkpoint, map_location=device, weights_only=True)
        self.codec = codec_for_version(payload['feature_version'])
        self.ruleset = ruleset_for_version(self.codec.FEATURE_VERSION)
        if payload.get('ruleset', self.ruleset) != self.ruleset:
            raise ValueError('Checkpoint ruleset/feature version mismatch')
        self.actor = Actor(payload['hidden'], self.codec.FEATURE_VERSION).to(device)
        self.actor.load_state_dict(payload['actor'])
        self.actor.eval()
        self.device, self.deterministic = device, deterministic
        self.metadata = {k:v for k,v in payload.items() if k != 'actor'}

    @torch.no_grad()
    def choose_action(self, obs):
        d = distribution(self.actor, [self.codec.encode_observation(obs)], [self.codec.encode_actions(obs)], self.device)
        index = d.logits.argmax(-1) if self.deterministic else d.sample()
        return obs['legal_actions'][int(index.item())]
