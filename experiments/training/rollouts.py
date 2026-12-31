"""Team-event trajectories: opponent actions advance to the next allied decision."""
from collections import Counter
from dataclasses import replace
import random
import numpy as np
import torch
from sgs2v2.engine import Game
from sgs2v2.agents.probability.agent import AgentParams, HeuristicAgent
from sgs2v2.agents.baselines.fixed import FixedRuleAgent
from sgs2v2.agents.mappo.features import codec_for_ruleset
from sgs2v2.agents.mappo.networks import distribution


def opponent_action(game, opponent):
    obs = game.observe(game.current)
    return (opponent.choose_action(obs) if opponent is not None
            else game.policy_rng.choice(obs['legal_actions']))


def team_step(game, action, team, opponent):
    """No step/reward is lost if the opponent ends the game between allied nodes."""
    if game.players[game.current]['team'] != team:
        raise ValueError('Not an allied decision')
    game.step(action)
    while not game.terminal and game.players[game.current]['team'] != team:
        game.step(opponent_action(game, opponent))
    done = game.terminal
    reward = float(done and game.winner == team)
    return reward, done


def gae(rewards, dones, values, last_values, gamma=1., lam=.95):
    """Only a true game terminal cuts bootstrap; rollout chunks bootstrap normally."""
    advantages = np.zeros_like(rewards)
    carry = np.zeros(rewards.shape[1], dtype=np.float32)
    for t in reversed(range(len(rewards))):
        next_value = last_values if t == len(rewards) - 1 else values[t + 1]
        live = 1. - dones[t]
        delta = rewards[t] + gamma * live * next_value - values[t]
        carry = delta + gamma * lam * live * carry
        advantages[t] = carry
    return advantages, advantages + values


class Collector:
    def __init__(self, seed, n_envs=8, critic_mode='centralized', opponent='balanced', ruleset='v0.1', feature_version=None):
        self.ruleset = ruleset
        self.feature_version = codec_for_ruleset(ruleset, feature_version).FEATURE_VERSION
        self.seed, self.n_envs, self.critic_mode = seed, n_envs, critic_mode
        self.opponent = HeuristicAgent() if opponent == 'balanced' else FixedRuleAgent() if opponent == 'fixed' else None
        self.opponent_name = opponent
        self.env_opponent_labels = [opponent] * n_envs
        self.opponent_pool = ([('fixed', FixedRuleAgent()),
                               ('balanced', HeuristicAgent()),
                               ('aggressive', HeuristicAgent(replace(AgentParams(), kill_damage=2.6, low_hp_bonus=3.4)))]
                              if opponent == 'pool' else None)
        if opponent not in ('fixed','balanced','random','pool'):
            raise ValueError(f'Unknown training opponent: {opponent}')
        self.pool_rng = random.Random(seed ^ 0x51A6E)
        self.env_opponents = [None] * n_envs
        self.opponent_game_counts = Counter()
        self.episodes = [0] * n_envs
        self.games = [None] * n_envs
        self.teams = [0] * n_envs
        self.observations = [None] * n_envs
        self.completed_games = 0
        self.completed_wins = 0
        self.completed_draws = 0
        for i in range(n_envs):
            self.reset(i)

    def reset(self, i):
        if self.opponent_pool is not None:
            label, agent = self.pool_rng.choice(self.opponent_pool)
            self.env_opponents[i] = agent
            self.env_opponent_labels[i] = label
        else:
            self.env_opponents[i] = self.opponent
            self.env_opponent_labels[i] = self.opponent_name
        self.teams[i] = (i + self.episodes[i]) % 2
        game = Game(100000000 * (self.seed + 1) + self.episodes[i] * self.n_envs + i, ruleset=getattr(self, 'ruleset', 'v0.1'))
        self.episodes[i] += 1
        self.games[i] = game
        while not game.terminal and game.players[game.current]['team'] != self.teams[i]:
            game.step(opponent_action(game, self.env_opponents[i]))
        if game.terminal:
            raise RuntimeError('Game ended before first allied decision')
        self.observations[i] = game.observe(game.current)

    def features(self):
        codec = codec_for_ruleset(getattr(self, 'ruleset', 'v0.1'), getattr(self, 'feature_version', None))
        local = [codec.encode_observation(o) for o in self.observations]
        actions = [codec.encode_actions(o) for o in self.observations]
        states = [codec.encode_critic(g, o, self.critic_mode, f) for g, o, f in zip(self.games, self.observations, local)]
        return local, actions, states

    @torch.no_grad()
    def collect(self, actor, critic, length, device='cpu'):
        fields = {k:[] for k in ('observations','action_features','states','actions','logprobs','values','rewards','dones')}
        teacher = getattr(self, 'teacher', None)
        if teacher is not None: fields['teacher_actions'] = []
        for _ in range(length):
            local, action_arrays, states = self.features()
            if teacher is not None:
                labels = [o['legal_actions'].index(teacher.choose_action(o)) for o in self.observations]
                fields['teacher_actions'].append(np.asarray(labels, dtype=np.int64))
            d = distribution(actor, local, action_arrays, device)
            picked = d.sample()
            values = critic(torch.as_tensor(np.stack(states), device=device)).cpu().numpy()
            indices = picked.cpu().numpy()
            rewards, dones = [], []
            for i, index in enumerate(indices):
                game = self.games[i]
                action = self.observations[i]['legal_actions'][int(index)]
                reward, done = team_step(game, action, self.teams[i], self.env_opponents[i])
                rewards.append(reward); dones.append(float(done))
                if done:
                    self.completed_games += 1
                    self.completed_wins += int(game.winner == self.teams[i])
                    self.completed_draws += int(game.winner is None)
                    self.opponent_game_counts[self.env_opponent_labels[i]] += 1
                    self.reset(i)
                else:
                    self.observations[i] = game.observe(game.current)
            for key, value in (('observations',local),('action_features',action_arrays),('states',states),
                               ('actions',indices),('logprobs',d.log_prob(picked).cpu().numpy()),
                               ('values',values),('rewards',rewards),('dones',dones)):
                fields[key].append(value)
        _, _, states = self.features()
        last_values = critic(torch.as_tensor(np.stack(states), device=device)).cpu().numpy()
        for key in ('observations','states','actions','logprobs','values','rewards','dones'):
            fields[key] = np.asarray(fields[key], dtype=np.float32 if key != 'actions' else np.int64)
        if 'teacher_actions' in fields:fields['teacher_actions']=np.asarray(fields['teacher_actions'],dtype=np.int64)
        fields['last_values'] = last_values
        return fields
