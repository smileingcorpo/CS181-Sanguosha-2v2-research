"""Team-event collection with independent recurrent memory per seat.

One actual allied decision is one transition, including responses and rescues.
Only the acting seat updates its recurrent state. Critic inputs may combine two
teammates' observations and training-only global state, never Actor inputs.
"""
import numpy as np
import torch
from sgs2v2.engine import Game
from sgs2v2.agents.probability.agent import HeuristicAgent
from sgs2v2.agents.baselines.fixed import FixedRuleAgent
from sgs2v2.agents.mappo.features import (ACTION_DIM, OBS_DIM, encode_observation, encode_actions, encode_action,
                                         encode_critic, onehot, codec_for_ruleset)
from sgs2v2.agents.paper_vdma.networks import actor_distribution
from experiments.training.rollouts import opponent_action, team_step


def critic_features(game, team, previous):
    codec = codec_for_ruleset(game.observe(game.current).get('ruleset', 'v0.1'))
    seats = [p['seat'] for p in game.players if p['team'] == team]
    local = [np.concatenate((codec.encode_observation(game.observe(s)) if game.players[s]['alive'] else np.zeros(codec.OBS_DIM, dtype=np.float32), previous[s], onehot(s, range(4))))
             .astype(np.float32) for s in seats]
    states = codec.encode_critic(game, game.observe(game.current), 'centralized')
    alive = np.asarray([float(game.players[s]['alive']) for s in seats], dtype=np.float32)
    return np.stack(local), states, alive


def team_potential(game, team):
    """Public-only potential, identically zero in every terminal state."""
    if game.terminal:
        return 0.
    hp = sum((1 if p['team'] == team else -1) * max(0, p['hp']) * int(p['alive']) for p in game.players)
    alive = sum((1 if p['team'] == team else -1) * int(p['alive']) for p in game.players)
    return .1 * hp / 8. + .2 * alive / 2.


def n_step_targets(rewards, dones, next_values, gamma, steps):
    """Finite n-step TD; no crossing an episode reset or bootstrapping a terminal.

    The tail of a collection block uses the available shorter return, bootstrapped
    at that boundary. Thus 'n=8' is a maximum of eight allied decisions.
    """
    rewards = np.asarray(rewards, dtype=np.float32)
    dones = np.asarray(dones, dtype=np.float32)
    next_values = np.asarray(next_values, dtype=np.float32)
    if steps < 1 or rewards.shape != dones.shape or rewards.shape != next_values.shape:
        raise ValueError('Invalid return horizon/shapes')
    output = np.zeros_like(rewards)
    for t in range(len(rewards)):
        discount = np.ones(rewards.shape[1:], dtype=np.float32)
        end = min(len(rewards), t + steps)
        for k in range(t, end):
            output[t] += discount * rewards[k]
            discount *= gamma * (1. - dones[k])
        output[t] += discount * next_values[end - 1]
    return torch.as_tensor(output)


class Collector:
    def __init__(self, seed, n_envs, hidden, ruleset='v0.1', return_steps=1, reward_mode='terminal', opponent='balanced'):
        self.seed, self.n_envs, self.hidden = seed, n_envs, hidden
        self.ruleset, self.return_steps, self.reward_mode = ruleset, return_steps, reward_mode
        if reward_mode not in ('terminal', 'potential') or return_steps < 1:
            raise ValueError('Invalid paper experiment variant')
        self.episodes = [0] * n_envs
        self.games = [None] * n_envs
        self.teams = [0] * n_envs
        self.previous = [None] * n_envs
        self.memories = [None] * n_envs
        self.opponent = HeuristicAgent() if opponent=='balanced' else FixedRuleAgent() if opponent=='fixed' else None
        self.completed_games = self.completed_wins = self.completed_draws = 0
        for i in range(n_envs):
            self.reset(i)

    @property
    def codec(self):
        return codec_for_ruleset(self.ruleset)

    def reset(self, i):
        self.teams[i] = (i + self.episodes[i]) % 2
        # Disjoint from legacy PPO collection and all validation/test ranges.
        self.games[i] = Game((300000000000 if self.ruleset == 'v0.1' else 400000000000) + self.seed * 10000000 + self.episodes[i] * self.n_envs + i, ruleset=self.ruleset)
        self.episodes[i] += 1
        self.previous[i] = [np.zeros(self.codec.ACTION_DIM, dtype=np.float32) for _ in range(4)]
        self.memories[i] = [torch.zeros(self.hidden) for _ in range(4)]
        g = self.games[i]
        while not g.terminal and g.players[g.current]['team'] != self.teams[i]:
            g.step(opponent_action(g, self.opponent))
        if g.terminal:
            raise RuntimeError('Game ended before first allied decision')

    def critic_batch(self):
        triples = [critic_features(g, t, p) for g, t, p in zip(self.games, self.teams, self.previous)]
        return tuple(torch.as_tensor(np.stack(a)) for a in zip(*triples))

    def detach_memories(self):
        self.memories = [[m.detach() for m in env] for env in self.memories]

    def collect(self, actor, critic, target, length, gamma):
        logs, entropies, values, targets = [], [], [], []
        all_rewards, all_dones, all_seats, all_external, all_next = [], [], [], [], []
        for _ in range(length):
            seats = [g.current for g in self.games]
            observations = [g.observe(s) for g, s in zip(self.games, seats)]
            d, memories = actor_distribution(actor, [self.codec.encode_observation(o) for o in observations],
                 [p[s] for p, s in zip(self.previous, seats)],
                 [m[s] for m, s in zip(self.memories, seats)], [self.codec.encode_actions(o) for o in observations])
            choices = d.sample()
            logs.append(d.log_prob(choices)); entropies.append(d.entropy())
            values.append(critic(*self.critic_batch()))
            rewards, dones, external = [], [], []
            for i, (s, index) in enumerate(zip(seats, choices.tolist())):
                action = observations[i]['legal_actions'][index]
                self.previous[i][s] = self.codec.encode_action(action)
                self.memories[i][s] = memories[i]
                before = team_potential(self.games[i], self.teams[i]) if self.reward_mode == 'potential' else 0.
                reward, done = team_step(self.games[i], action, self.teams[i], self.opponent)
                external.append(reward)
                if self.reward_mode == 'potential':
                    reward += gamma * team_potential(self.games[i], self.teams[i]) - before
                rewards.append(reward); dones.append(float(done))
                if done:
                    self.completed_games += 1
                    self.completed_wins += int(self.games[i].winner == self.teams[i])
                    self.completed_draws += int(self.games[i].winner is None)
                    self.reset(i)
            with torch.no_grad():
                # Terminal reset states are masked; no terminal bootstrap leakage.
                next_values = target(*self.critic_batch())
                targets.append(torch.tensor(rewards) + gamma * (1. - torch.tensor(dones)) * next_values)
                all_next.append(next_values.cpu().numpy())
            all_rewards.append(rewards); all_dones.append(dones); all_seats.append(seats); all_external.append(external)
        self.detach_memories()
        return {'logprobs':torch.stack(logs), 'entropy':torch.stack(entropies),
                'values':torch.stack(values), 'targets':(torch.stack(targets) if self.return_steps == 1 else n_step_targets(all_rewards, all_dones, all_next, gamma, self.return_steps)),
                'external_rewards':np.asarray(all_external),
                'rewards':np.asarray(all_rewards), 'dones':np.asarray(all_dones), 'seats':all_seats}
