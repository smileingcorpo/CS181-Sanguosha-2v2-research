"""Train shared sequential-team PPO; centralized and local-critic information ablation.

Run: python -B -m experiments.training.train_mappo --out RUN --steps 1000000
Only load full training checkpoints you created/trust (they contain Python env objects).
"""
from __future__ import annotations
import argparse
from dataclasses import asdict
import hashlib
import json
import math
import os
from pathlib import Path
import random
import time
import numpy as np
import torch
from sgs2v2.agents.mappo.features import codec_for_ruleset
# Keep Actor available to the historical frozen-checkpoint reconstruction entry point.
from sgs2v2.agents.mappo.networks import Actor, Critic, distribution, training_actor
from .rollouts import Collector, gae
from .evaluate import evaluate_actor
from experiments.maintenance.resume_frozen_mappo import retry_writer


@retry_writer
def atomic_json(path, obj):
    path = Path(path)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(obj, indent=2, allow_nan=False), encoding='utf-8')
    temp.replace(path)


@retry_writer
def atomic_torch(path, obj):
    path = Path(path)
    temp = path.with_suffix(path.suffix + '.tmp')
    torch.save(obj, temp)
    temp.replace(path)


def source_hashes():
    root = Path(__file__).resolve().parents[2]
    paths = sorted([*root.joinpath('sgs2v2').rglob('*.py'), *root.joinpath('experiments/training').rglob('*.py'),
                    root / 'experiments/evaluation/benchmark_belief_rollout.py',
                    root / 'experiments/maintenance/__init__.py',
                    root / 'experiments/maintenance/resume_frozen_mappo.py'])
    return {p.relative_to(root).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}


def ppo_update(actor, critic, actor_optim, critic_optim, rollout, args, device):
    advantages, targets = gae(rollout['rewards'], rollout['dones'], rollout['values'],
                              rollout['last_values'], args.gamma, args.gae_lambda)
    observations = rollout['observations'].reshape(-1, rollout['observations'].shape[-1])
    states = torch.as_tensor(rollout['states'].reshape(-1, rollout['states'].shape[-1]), device=device)
    action_features = [a for tick in rollout['action_features'] for a in tick]
    old_logprobs = torch.as_tensor(rollout['logprobs'].ravel(), device=device)
    picked = torch.as_tensor(rollout['actions'].ravel(), device=device)
    advantage = torch.as_tensor(advantages.ravel(), device=device)
    choice_mask = torch.as_tensor([len(a)>1 for a in action_features], device=device)
    choice_only = getattr(args, 'choice_only_actor', False)
    norm = advantage[choice_mask] if choice_only and choice_mask.any() else advantage
    advantage = (advantage - norm.mean()) / (norm.std(unbiased=False) + 1e-8)
    returns = torch.as_tensor(targets.ravel(), device=device)
    teacher_actions = torch.as_tensor(rollout['teacher_actions'].ravel(),device=device) if 'teacher_actions' in rollout else None
    expert_coef = getattr(args,'current_expert_coef',0.)
    expert_losses = []
    metrics = []
    early_stop = False
    for epoch in range(args.epochs):
        for ids in np.array_split(np.random.permutation(len(observations)), math.ceil(len(observations) / args.minibatch)):
            idx = torch.as_tensor(ids, device=device)
            d = distribution(actor, observations[ids], [action_features[int(i)] for i in ids], device)
            logratio = d.log_prob(picked[idx]) - old_logprobs[idx]
            ratio = logratio.exp()
            unclipped = ratio * advantage[idx]
            clipped = ratio.clamp(1. - args.clip, 1. + args.clip) * advantage[idx]
            active = choice_mask[idx] if choice_only else torch.ones_like(picked[idx], dtype=torch.bool)
            entropy = d.entropy()[active].mean() if active.any() else d.entropy().sum()*0.
            surrogate = torch.minimum(unclipped, clipped)
            actor_loss = (-surrogate[active].mean() if active.any() else surrogate.sum()*0.) - getattr(args,'current_entropy',args.entropy) * entropy
            if teacher_actions is not None and expert_coef > 0:
                expert_logprobs = d.log_prob(teacher_actions[idx])
                expert_loss = -expert_logprobs[active].mean() if active.any() else expert_logprobs.sum()*0.
                actor_loss = actor_loss + expert_coef * expert_loss
                expert_losses.append(float(expert_loss.detach()))
            value_loss = .5 * (critic(states[idx]) - returns[idx]).square().mean()
            if not torch.isfinite(actor_loss + value_loss):
                raise FloatingPointError('Non-finite PPO loss')
            actor_optim.zero_grad(set_to_none=True)
            actor_loss.backward()
            actor_grad = torch.nn.utils.clip_grad_norm_(actor.parameters(), .5, error_if_nonfinite=True)
            if active.any(): actor_optim.step()
            critic_optim.zero_grad(set_to_none=True)
            value_loss.backward()
            torch.nn.utils.clip_grad_norm_(critic.parameters(), .5, error_if_nonfinite=True)
            critic_optim.step()
            with torch.no_grad():
                kl_terms = ((ratio - 1.) - logratio)
                kl = (kl_terms[active].mean().item() if active.any() else 0.) if choice_only else kl_terms.mean().item()
                metrics.append([actor_loss.item(), value_loss.item(), entropy.item(), kl,
                                ((ratio - 1.).abs() > args.clip).float().mean().item(), float(actor_grad)])
            if args.target_kl > 0 and kl > args.target_kl:
                early_stop = True
                break
        if early_stop:
            break
    result = dict(zip(('actor_loss','critic_loss','entropy','approx_kl','clip_fraction','actor_gradient_norm'),
                      np.asarray(metrics).mean(axis=0).tolist()))
    result.update(optimization_batches=len(metrics), early_stop_kl=early_stop,
                  advantage_mean=float(advantages.mean()), target_mean=float(targets.mean()))
    if choice_only or getattr(args,'entropy_final',None) is not None or getattr(args,'learning_rate_final',None) is not None:
        result.update(choice_fraction=float(choice_mask.float().mean()),
                      entropy_coefficient=float(getattr(args,'current_entropy',args.entropy)),
                      learning_rate=float(actor_optim.param_groups[0]['lr']))
    if expert_losses: result.update(expert_loss=float(np.mean(expert_losses)),expert_coefficient=expert_coef)
    return result


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--steps', type=int, default=1000000, help='Allied actual decision nodes, not role turns')
    p.add_argument('--ruleset', choices=('v0.1','v0.2','v0.3'), default='v0.1')
    p.add_argument('--seed', type=int, default=11)
    p.add_argument('--target-context', action='store_true', help='v0.3 only: give each legal action its target public features')
    p.add_argument('--critic-mode', choices=('centralized','local'), default='centralized')
    p.add_argument('--opponent', choices=('balanced','fixed','random','pool'), default='balanced')
    p.add_argument('--device', choices=('cpu','cuda'), default='cpu')
    p.add_argument('--threads', type=int, default=1)
    p.add_argument('--n-envs', type=int, default=8)
    p.add_argument('--horizon', type=int, default=128)
    p.add_argument('--hidden', type=int, default=128)
    p.add_argument('--epochs', type=int, default=4)
    p.add_argument('--minibatch', type=int, default=256)
    p.add_argument('--learning-rate', type=float, default=3e-4)
    p.add_argument('--clip', type=float, default=.2)
    p.add_argument('--entropy', type=float, default=.01)
    p.add_argument('--gamma', type=float, default=1.)
    p.add_argument('--gae-lambda', type=float, default=.95)
    p.add_argument('--target-kl', type=float, default=.03)
    p.add_argument('--eval-every', type=int, default=50000)
    p.add_argument('--eval-pairs', type=int, default=50)
    p.add_argument('--final-pairs', type=int, default=100)
    p.add_argument('--max-hours', type=float, default=0., help='0 means no wall-time cap; resume later if capped')
    p.add_argument('--init-actor', default='', help='Trusted observation-only Actor initialization; does not initialize Critic or optimizer')
    p.add_argument('--expert-coef',type=float,default=0.)
    p.add_argument('--expert-policy',choices=('heuristic','fixed'),default='heuristic')
    p.add_argument('--choice-only-actor',action='store_true')
    p.add_argument('--entropy-final',type=float,default=None)
    p.add_argument('--learning-rate-final',type=float,default=None)
    p.add_argument('--expert-decay-steps',type=int,default=500000)
    p.add_argument('--validation-seed',type=int,default=90000000)
    p.add_argument('--test-seed',type=int,default=95000000)
    p.add_argument('--validation-opponents',nargs='+',choices=('balanced','fixed','aggressive','random'),default=['balanced'])
    p.add_argument('--final-opponents',nargs='+',choices=('balanced','fixed','aggressive','random','structure_111'),default=['balanced','random','aggressive'])
    p.add_argument('--save-best-validation',action='store_true')
    p.add_argument('--archive-full',action='store_true')
    p.add_argument('--save-evaluation-rows',action='store_true')
    p.add_argument('--resume', action='store_true')
    a = p.parse_args()
    for key in ('steps','threads','n_envs','horizon','hidden','epochs','minibatch','eval_every','eval_pairs','final_pairs'):
        if getattr(a,key) <= 0:
            p.error(key + ' must be positive')
    if a.seed < 0 or a.max_hours < 0 or not 0 < a.gamma <= 1 or not 0 <= a.gae_lambda <= 1:
        p.error('Invalid seed, time limit, gamma, or lambda')
    if 'structure_111' in a.final_opponents and a.ruleset!='v0.3':p.error('structure_111 requires v0.3')
    if a.target_context and a.ruleset != 'v0.3':p.error('--target-context requires v0.3')
    if a.expert_coef < 0 or a.expert_decay_steps <= 0 or min(a.validation_seed,a.test_seed)<0:
        p.error('Invalid expert or evaluation configuration')
    if len(set(a.validation_opponents)) != len(a.validation_opponents) or len(set(a.final_opponents)) != len(a.final_opponents):p.error('Duplicate opponents')
    if a.learning_rate <= 0 or not 0 < a.clip < 1 or a.entropy < 0:
        p.error('Invalid PPO optimizer parameters')
    if a.entropy_final is not None and a.entropy_final < 0: p.error('Negative final entropy')
    if a.learning_rate_final is not None and a.learning_rate_final <= 0: p.error('Nonpositive final learning rate')
    return a


def main():
    args = parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.resume and not (args.out / 'latest.pt').exists():
        raise ValueError('No checkpoint to resume')
    if not args.resume and any(args.out.iterdir()):
        raise ValueError('Use an empty output directory or --resume')
    lock = args.out / 'runner.lock'
    with lock.open('x', encoding='utf-8') as f:
        f.write(str(os.getpid()))
    status = 'starting'
    steps, update, elapsed_before, next_eval = 0, 0, 0., args.eval_every
    tick = time.perf_counter()
    try:
        torch.set_num_threads(args.threads)
        torch.use_deterministic_algorithms(True)
        if args.device == 'cuda' and not torch.cuda.is_available():
            raise ValueError('CUDA unavailable')
        random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
        config = {k:v for k,v in vars(args).items() if k not in ('out','resume','max_hours','steps')}
        if args.entropy_final is not None or args.learning_rate_final is not None:
            config['schedule_total_steps']=args.steps
        if args.init_actor:
            config['initial_actor_sha256'] = hashlib.sha256(Path(args.init_actor).read_bytes()).hexdigest()
        hashes = source_hashes()
        feature_version = codec_for_ruleset(args.ruleset, 4 if args.target_context else None).FEATURE_VERSION
        actor, critic = training_actor(args.hidden, feature_version).to(args.device), Critic(args.hidden, feature_version).to(args.device)
        if args.init_actor and not args.resume:
            init = torch.load(args.init_actor,map_location=args.device,weights_only=True)
            if init['feature_version'] != feature_version or init['hidden'] != args.hidden:raise ValueError('Initialization feature/hidden mismatch')
            actor.load_state_dict(init['actor'])
        actor_optim = torch.optim.Adam(actor.parameters(), lr=args.learning_rate, eps=1e-5)
        critic_optim = torch.optim.Adam(critic.parameters(), lr=args.learning_rate, eps=1e-5)
        collector = Collector(args.seed, args.n_envs, args.critic_mode, args.opponent, args.ruleset, feature_version)
        if args.resume:
            # Full local checkpoints contain Game objects. Never load untrusted files.
            saved = torch.load(args.out / 'latest.pt', map_location=args.device, weights_only=False)
            if saved['config'] != config or saved['source_sha256'] != hashes:
                raise ValueError('Resume config/source mismatch; use the original source snapshot')
            actor.load_state_dict(saved['actor']); critic.load_state_dict(saved['critic'])
            actor_optim.load_state_dict(saved['actor_optimizer']); critic_optim.load_state_dict(saved['critic_optimizer'])
            collector = saved['collector']
            steps, update, elapsed_before, next_eval = saved['steps'], saved['update'], saved['elapsed_seconds'], saved['next_eval']
            random.setstate(saved['python_rng']); np.random.set_state(saved['numpy_rng']); torch.set_rng_state(saved['torch_rng'].cpu())
            if args.device == 'cuda': torch.cuda.set_rng_state_all(saved['cuda_rng'])
        from sgs2v2.agents.probability.agent import HeuristicAgent
        from sgs2v2.agents.baselines.fixed import FixedRuleAgent
        teacher = FixedRuleAgent() if args.expert_policy == 'fixed' else HeuristicAgent()
        collector.teacher = teacher if args.expert_coef > 0 else None
        best_path = args.out/'actor_best_validation.pt'
        best_score = torch.load(best_path,map_location='cpu',weights_only=True).get('validation_score',-1.) if best_path.exists() else -1.
        metadata = {'feature_version':feature_version, 'ruleset':args.ruleset, 'hidden':args.hidden, 'seed':args.seed,
                    'critic_mode':args.critic_mode, 'opponent':args.opponent, 'algorithm':'shared sequential-team PPO',
                    'reward':'win=1,loss=draw=0; intermediate=0; gamma=1 by default'}
        if args.init_actor:metadata['initial_actor_sha256']=config['initial_actor_sha256']
        if args.expert_coef > 0:metadata['algorithm']='imitation initialization + sequential-team PPO with decaying expert loss'
        elif args.init_actor:metadata['algorithm']='imitation initialization + sequential-team PPO'
        atomic_json(args.out / 'config.json', {'config':config,'source_sha256':hashes,'metadata':metadata,
                                               'torch_version':str(torch.__version__),'device':args.device})

        def checkpoint(archive=False):
            elapsed = elapsed_before + time.perf_counter() - tick
            payload = {'config':config,'source_sha256':hashes, 'actor':actor.state_dict(),
                'critic':critic.state_dict(),'actor_optimizer':actor_optim.state_dict(),'critic_optimizer':critic_optim.state_dict(),
                'collector':collector,'steps':steps,'update':update,'elapsed_seconds':elapsed,'next_eval':next_eval,
                'python_rng':random.getstate(),'numpy_rng':np.random.get_state(),'torch_rng':torch.get_rng_state(),
                'cuda_rng':torch.cuda.get_rng_state_all() if args.device == 'cuda' else []}
            atomic_torch(args.out / 'latest.pt',payload)
            if archive and args.archive_full:atomic_torch(args.out/f'full_step_{steps:09d}.pt',payload)
            actor_payload = {**metadata,'steps':steps,'actor':actor.state_dict()}
            atomic_torch(args.out / 'actor_latest.pt', actor_payload)
            if archive:
                atomic_torch(args.out / f'actor_step_{steps:09d}.pt', actor_payload)

        def write_status(extra=None):
            elapsed = elapsed_before + time.perf_counter() - tick
            payload = {'status':status,'pid':os.getpid(),'steps':steps,'target_steps':args.steps,'updates':update,
                       'completed_training_games':collector.completed_games,'training_wins':collector.completed_wins,
                       'elapsed_seconds':elapsed,'steps_per_second':steps / max(elapsed,1e-6),'critic_mode':args.critic_mode,
                       'seed':args.seed, 'opponent_game_counts':dict(getattr(collector,'opponent_game_counts',{})),
                       **(extra or {})}
            atomic_json(args.out / 'status.json', payload)
            (args.out / 'STATUS.md').write_text(f"# MAPPO training\n\nStatus: {status}\nSteps: {steps}/{args.steps}\n"
                f"Completed training games: {collector.completed_games}\nCritic: {args.critic_mode}\nSeed: {args.seed}\n"
                f"Decision steps/s: {payload['steps_per_second']:.1f}\n", encoding='utf-8')

        if args.save_best_validation and not args.resume:
            before=torch.get_rng_state()
            initial=[evaluate_actor(actor,args.eval_pairs,args.validation_seed,args.device,o) for o in args.validation_opponents]
            best_score=float(np.mean([e['win_rate'] for e in initial]))
            atomic_torch(best_path,{**metadata,'steps':0,'actor':actor.state_dict(),'validation_score':best_score,'selection_split':'validation_only'})
            atomic_json(args.out/'initial_validation.json',{'steps':0,'win_rate':best_score,'results':initial})
            torch.set_rng_state(before)
        status = 'running'
        checkpoint(); write_status()
        while steps < args.steps:
            if args.max_hours and time.perf_counter() - tick >= args.max_hours * 3600:
                status = 'time_limit'; break
            args.current_expert_coef = args.expert_coef * max(0.,1.-steps/args.expert_decay_steps)
            collector.teacher = teacher if args.current_expert_coef > 0 else None
            fraction = min(1.,steps/args.steps)
            args.current_entropy = args.entropy if args.entropy_final is None else args.entropy+(args.entropy_final-args.entropy)*fraction
            lr = args.learning_rate if args.learning_rate_final is None else args.learning_rate+(args.learning_rate_final-args.learning_rate)*fraction
            for optimizer in (actor_optim,critic_optim):
                for param_group in optimizer.param_groups: param_group['lr']=lr
            rollout = collector.collect(actor, critic, args.horizon, args.device)
            metrics = ppo_update(actor, critic, actor_optim, critic_optim, rollout, args, args.device)
            steps += args.horizon * args.n_envs; update += 1
            row = {**metrics,'steps':steps,'update':update,'completed_games':collector.completed_games,
                   'training_win_rate':collector.completed_wins / max(1,collector.completed_games),
                   'elapsed_seconds':elapsed_before+time.perf_counter()-tick}
            with (args.out / 'metrics.jsonl').open('a',encoding='utf-8') as f:
                f.write(json.dumps(row,allow_nan=False)+'\n')
            if steps >= next_eval or steps >= args.steps:
                # Validation seeds never occur in collection; final testing uses a third seed range.
                before = torch.get_rng_state()
                evaluations = [evaluate_actor(actor,args.eval_pairs,args.validation_seed,args.device,opponent) for opponent in args.validation_opponents]
                evaluation = dict(evaluations[0])
                if len(evaluations)>1:
                    evaluation.update(win_rate=float(np.mean([e['win_rate'] for e in evaluations])),games=sum(e['games'] for e in evaluations),wins=sum(e['wins'] for e in evaluations),draws=sum(e['draws'] for e in evaluations),opponent='validation_portfolio',results=evaluations)
                    evaluation.pop('paired_bootstrap_95_ci',None)
                if args.save_best_validation and evaluation['win_rate']>best_score:
                    best_score=evaluation['win_rate']
                    atomic_torch(best_path,{**metadata,'steps':steps,'actor':actor.state_dict(),'validation_score':best_score,'selection_split':'validation_only'})
                torch.set_rng_state(before)
                evaluation.update(steps=steps, split='validation')
                with (args.out / 'evaluations.jsonl').open('a',encoding='utf-8') as f:
                    f.write(json.dumps(evaluation,allow_nan=False)+'\n')
                print(f"validation steps={steps} wins={evaluation['wins']}/{evaluation['games']} "
                      f"draws={evaluation['draws']}",flush=True)
                while next_eval <= steps: next_eval += args.eval_every
                checkpoint(archive=True)
            elif update % 10 == 0:
                checkpoint()
            write_status()
            if update % 10 == 0:
                print(f'update={update} steps={steps} games={collector.completed_games} loss={metrics["actor_loss"]:.4f}',flush=True)
        checkpoint(archive=True)
        if steps >= args.steps:
            status = 'testing'; write_status()
            results = [evaluate_actor(actor,args.final_pairs,args.test_seed,args.device,opponent,return_rows=args.save_evaluation_rows)
                       for opponent in args.final_opponents]
            atomic_json(args.out / 'final_evaluation.json', {'steps':steps,'split':'test','results':results,
                         'note':'Final checkpoint, greedy deployment; no best-test checkpoint selection'})
            if args.save_best_validation:
                selected=torch.load(best_path,map_location=args.device,weights_only=True)
                actor.load_state_dict(selected['actor'])
                results=[evaluate_actor(actor,args.final_pairs,args.test_seed,args.device,o,return_rows=args.save_evaluation_rows) for o in args.final_opponents]
                atomic_json(args.out/'best_validation_evaluation.json',{'steps':selected['steps'],'split':'test','selection_split':'validation_only','results':results,'note':'Selected before test; no selection on test results'})
            status = 'complete'
        write_status()
    except BaseException as exc:
        status = 'interrupted' if isinstance(exc,KeyboardInterrupt) else 'failed'
        if 'collector' in locals() and 'write_status' in locals():
            write_status({'error':repr(exc)})
        else:
            atomic_json(args.out / 'status.json', {'status':status,'error':repr(exc),'steps':steps})
        raise
    finally:
        lock.unlink(missing_ok=True)


if __name__ == '__main__':
    main()
