"""Train the explicitly adapted SGS-VDMA core and a matched recurrent-AC control.

Online one-step TD actor-critic, not PPO. Full checkpoints are trusted local files
containing collector objects. Deployment checkpoints contain Actor tensors only.
"""
from __future__ import annotations
import argparse
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import random
import time
import numpy as np
import torch
from torch.nn.utils import clip_grad_norm_
from sgs2v2.engine import Game
from sgs2v2.agents.probability.agent import HeuristicAgent
from sgs2v2.agents.mappo.features import FEATURE_VERSION, codec_for_ruleset
from sgs2v2.agents.paper_vdma.networks import VERSION, RecurrentActor, make_critic
from sgs2v2.agents.paper_vdma.agent import PaperVDMAAgent
from experiments.training.train_mappo import atomic_json, atomic_torch
from .collector import Collector


def source_hashes():
    root = Path(__file__).resolve().parents[3]
    paths = sorted([*root.joinpath('sgs2v2').rglob('*.py'), *root.joinpath('experiments').rglob('*.py')])
    return {p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}


def update(actor, critic, actor_optimizer, critic_optimizer, data, entropy=.01):
    delta = data['targets'] - data['values']
    policy_loss = -(data['logprobs'] * delta.detach()).mean()
    entropy_value = data['entropy'].mean()
    actor_loss = policy_loss - entropy * entropy_value
    critic_loss = delta.square().mean()
    actor_optimizer.zero_grad(); critic_optimizer.zero_grad()
    actor_loss.backward(); critic_loss.backward()
    actor_norm = clip_grad_norm_(actor.parameters(), .5)
    critic_norm = clip_grad_norm_(critic.parameters(), .5)
    if not all(torch.isfinite(v).all() for v in (actor_loss, critic_loss, actor_norm, critic_norm)):
        raise FloatingPointError('Non-finite loss/gradient; no invalid checkpoint accepted')
    actor_optimizer.step(); critic_optimizer.step()
    return {'actor_loss':float(actor_loss.detach()), 'critic_loss':float(critic_loss.detach()),
            'entropy':float(entropy_value.detach()), 'advantage_mean':float(delta.detach().mean()),
            'actor_grad_norm':float(actor_norm), 'critic_grad_norm':float(critic_norm),
            'terminal_transitions':int(data['dones'].sum())}


@torch.no_grad()
def evaluate(actor, pairs, seed, ruleset='v0.1', opponent_name='balanced', return_rows=False):
    wins = draws = decisions = 0
    rows = []
    for offset in range(pairs):
        for team in (0, 1):
            game = Game(seed + offset, ruleset=ruleset)
            agents = {s:PaperVDMAAgent(actor=actor) for s in range(4) if game.players[s]['team'] == team}
            from sgs2v2.agents.baselines.fixed import FixedRuleAgent
            from sgs2v2.agents.baselines.random import RandomAgent
            from dataclasses import replace
            from sgs2v2.agents.probability.agent import AgentParams
            if opponent_name not in ('balanced','fixed','aggressive','random'):
                raise ValueError('Unknown opponent')
            opponent = FixedRuleAgent() if opponent_name == 'fixed' else None if opponent_name == 'random' else HeuristicAgent(replace(AgentParams(),kill_damage=2.6,low_hp_bonus=3.4)) if opponent_name == 'aggressive' else HeuristicAgent()
            safety = 0
            while not game.terminal:
                obs = game.observe(game.current)
                if game.current in agents:
                    action = agents[game.current].choose_action(obs); decisions += 1
                else:
                    action = opponent.choose_action(obs) if opponent else game.policy_rng.choice(obs['legal_actions'])
                game.step(action); safety += 1
                if safety > 10000:
                    raise RuntimeError('Safety cap exceeded, not a recorded draw')
            wins += int(game.winner == team); draws += int(game.winner is None)
            if return_rows:
                rows.append(dict(seed=seed+offset, candidate_team=team, win=int(game.winner==team), draw=int(game.winner is None), decisions=safety))
    return {'games':2*pairs, 'wins':wins, 'draws':draws, 'losses':2*pairs-wins-draws,
            'win_rate':wins/max(1,2*pairs), 'candidate_decisions':decisions, 'opponent':opponent_name, **({'rows':rows} if return_rows else {})}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--mode', choices=('vdma_core', 'recurrent_ac'), default='vdma_core')
    p.add_argument('--seed', type=int, default=11)
    p.add_argument('--ruleset', choices=('v0.1','v0.2','v0.3'), default='v0.1')
    p.add_argument('--opponent', choices=('balanced','fixed','random'), default='balanced')
    p.add_argument('--return-steps', type=int, default=1)
    p.add_argument('--reward-mode', choices=('terminal','potential'), default='terminal')
    p.add_argument('--validation-seed', type=int, default=106800000)
    p.add_argument('--validation-opponents', nargs='+', choices=('balanced','fixed','aggressive','random'), default=['balanced'])
    p.add_argument('--save-best-validation', action='store_true')
    p.add_argument('--archive-full', action='store_true')
    p.add_argument('--steps', type=int, default=1000000)
    p.add_argument('--n-envs', type=int, default=8)
    p.add_argument('--horizon', type=int, default=32)
    p.add_argument('--hidden', type=int, default=64)
    p.add_argument('--mix-hidden', type=int, default=32)
    p.add_argument('--gamma', type=float, default=.999)
    p.add_argument('--actor-lr', type=float, default=1e-4)
    p.add_argument('--critic-lr', type=float, default=1e-3)
    p.add_argument('--entropy', type=float, default=.01)
    p.add_argument('--target-every', type=int, default=400, help='Allied decision transitions; sync at next update boundary')
    p.add_argument('--eval-every', type=int, default=100000)
    p.add_argument('--eval-pairs', type=int, default=30)
    p.add_argument('--resume', action='store_true')
    p.add_argument('--stop-after-updates', type=int, default=0, help='Diagnostic stop, full checkpoint preserved')
    a = p.parse_args()
    if min(a.steps,a.n_envs,a.horizon,a.hidden,a.mix_hidden,a.target_every,a.eval_every,a.return_steps) <= 0 or a.eval_pairs < 0:
        p.error('Positive budgets/dimensions required; validation pairs may be zero')
    if not 0 <= a.gamma <= 1 or min(a.actor_lr,a.critic_lr) <= 0 or a.entropy < 0:
        p.error('Invalid learning parameters')
    torch.set_num_threads(1)
    a.out = a.out.resolve(); a.out.mkdir(parents=True,exist_ok=True)
    config = {k:v for k,v in vars(a).items() if k not in ('out','resume','stop_after_updates')}
    hashes = source_hashes()
    lock = a.out/'training.lock'
    with lock.open('x') as f: f.write(str(os.getpid()))
    try:
        random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
        feature_version = codec_for_ruleset(a.ruleset).FEATURE_VERSION
        actor = RecurrentActor(a.hidden, feature_version)
        critic = make_critic(a.mode,a.hidden,a.mix_hidden,feature_version)
        target = deepcopy(critic).requires_grad_(False)
        ao = torch.optim.Adam(actor.parameters(),lr=a.actor_lr,eps=1e-8)
        co = torch.optim.Adam(critic.parameters(),lr=a.critic_lr,eps=1e-8)
        steps = updates = 0; next_eval = a.eval_every; next_target = a.target_every; elapsed_before = 0.
        best_validation = -1.
        checkpoint_path = a.out/'latest.pt'
        if checkpoint_path.exists():
            if not a.resume: raise ValueError('Existing run requires --resume')
            state = torch.load(checkpoint_path,weights_only=False,map_location='cpu')
            if state['config'] != config or state['source_sha256'] != hashes:
                raise ValueError('Resume source/config mismatch')
            actor.load_state_dict(state['actor']); critic.load_state_dict(state['critic']); target.load_state_dict(state['target'])
            ao.load_state_dict(state['actor_optimizer']); co.load_state_dict(state['critic_optimizer'])
            collector = state['collector']; steps = state['steps']; updates = state['updates']
            best_validation = state.get('best_validation', -1.)
            next_eval = state['next_eval']; next_target = state['next_target']; elapsed_before = state['elapsed_seconds']
            random.setstate(state['python_rng']); np.random.set_state(state['numpy_rng']); torch.set_rng_state(state['torch_rng'])
            for name in ('metrics.jsonl','evaluations.jsonl'):
                path = a.out/name
                if path.exists():
                    rows = [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines() if line]
                    orphaned = [r for r in rows if r['steps'] > steps]
                    if orphaned:
                        with (a.out/'orphaned_logs.jsonl').open('a') as handle:
                            for r in orphaned: handle.write(json.dumps({'file':name,'row':r})+'\n')
                        path.write_text(''.join(json.dumps(r)+'\n' for r in rows if r['steps'] <= steps))
        else:
            collector = Collector(a.seed,a.n_envs,a.hidden,a.ruleset,a.return_steps,a.reward_mode,a.opponent)
        atomic_json(a.out/'config.json',{'config':config,'source_sha256':hashes,
            'classification':'paper-inspired SGS-VDMA core adaptation; not full reproduction',
            'reward':a.reward_mode, 'return_steps':a.return_steps,
            'classification_note':'VDMA core or MAPG-inspired AC adaptation; no classifier intrinsic reward; not exact reproduction',
            'optimizer':'one on-policy n-step TD update per collected chunk, no PPO clipping/replay',
            'device':'cpu','torch_version':str(torch.__version__)})
        start = time.perf_counter()
        def checkpoint(archive=False):
            elapsed = elapsed_before+time.perf_counter()-start
            atomic_torch(checkpoint_path,{'config':config,'source_sha256':hashes,
                'actor':actor.state_dict(),'critic':critic.state_dict(),'target':target.state_dict(),
                'actor_optimizer':ao.state_dict(),'critic_optimizer':co.state_dict(),
                'collector':collector,'steps':steps,'updates':updates,'next_eval':next_eval,
                'next_target':next_target,'elapsed_seconds':elapsed,'best_validation':best_validation,
                'python_rng':random.getstate(),'numpy_rng':np.random.get_state(),'torch_rng':torch.get_rng_state()})
            payload = {'paper_version':VERSION,'feature_version':feature_version,'hidden':a.hidden,
                'ruleset':a.ruleset,'mode':a.mode,'seed':a.seed,'steps':steps,'actor':actor.state_dict()}
            atomic_torch(a.out/'actor_latest.pt',payload)
            if archive:
                atomic_torch(a.out/f'actor_step_{steps:09d}.pt',payload)
                if a.archive_full:
                    import shutil
                    shutil.copy2(checkpoint_path, a.out/f'full_step_{steps:09d}.pt')
        def status(label,**extra):
            elapsed = elapsed_before+time.perf_counter()-start
            atomic_json(a.out/'status.json',{'status':label,'pid':os.getpid(),'steps':steps,
                'target_steps':a.steps,'updates':updates,'mode':a.mode,'seed':a.seed,
                'completed_training_games':collector.completed_games,
                'training_wins':collector.completed_wins,'elapsed_seconds':elapsed,
                'steps_per_second':steps/max(elapsed,1e-6),**extra})
        def validation():
            nonlocal best_validation
            results = [evaluate(actor,a.eval_pairs,a.validation_seed,a.ruleset,name) for name in a.validation_opponents]
            score = float(np.mean([r['win_rate'] for r in results]))
            row = dict(results[0], results=results, score=score, steps=steps, split='validation', checkpoint_selection='validation portfolio mean only')
            with (a.out/'evaluations.jsonl').open('a',encoding='utf-8') as f: f.write(json.dumps(row)+'\n')
            if a.save_best_validation and score > best_validation:
                best_validation = score
                atomic_torch(a.out/'actor_best.pt',dict(paper_version=VERSION,feature_version=feature_version,hidden=a.hidden,ruleset=a.ruleset,mode=a.mode,seed=a.seed,steps=steps,actor=actor.state_dict()))
                atomic_json(a.out/'best_validation.json', row)
            return row
        status('running'); checkpoint()
        if a.save_best_validation and updates == 0 and best_validation < 0:
            validation(); checkpoint(archive=True)
        try:
            while steps < a.steps:
                actor.train(); critic.train()
                data = collector.collect(actor,critic,target,a.horizon,a.gamma)
                metrics = update(actor,critic,ao,co,data,a.entropy)
                steps += a.n_envs*a.horizon; updates += 1
                if steps >= next_target:
                    target.load_state_dict(critic.state_dict())
                    while next_target <= steps: next_target += a.target_every
                row = {**metrics,'steps':steps,'updates':updates,'games':collector.completed_games,
                       'training_win_rate':collector.completed_wins/max(1,collector.completed_games),
                       'elapsed_seconds':elapsed_before+time.perf_counter()-start}
                with (a.out/'metrics.jsonl').open('a') as f: f.write(json.dumps(row,allow_nan=False)+'\n')
                if steps >= next_eval or steps >= a.steps:
                    result = validation()
                    while next_eval <= steps: next_eval += a.eval_every
                    checkpoint(archive=True)
                    print(f"validation mode={a.mode} seed={a.seed} steps={steps} wins={result['wins']}/{result['games']}",flush=True)
                elif updates % 10 == 0: checkpoint()
                status('running')
                if a.stop_after_updates and updates >= a.stop_after_updates: break
            checkpoint(archive=True)
            status('complete' if steps >= a.steps else 'diagnostic_stop')
        except BaseException as exc:
            # Latest saved full checkpoint is consistent; never save a partly applied failed update.
            status('interrupted' if isinstance(exc,KeyboardInterrupt) else 'failed',error=repr(exc))
            raise
    finally:
        lock.unlink(missing_ok=True)


if __name__ == '__main__': main()
