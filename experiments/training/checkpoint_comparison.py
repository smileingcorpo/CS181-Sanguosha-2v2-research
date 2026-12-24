"""Reconstruct frozen PPO checkpoints and compare training budgets on paired holdout games.

Run this file as a script: workers import ONLY the reference source snapshot.
Original outputs are read-only. A checkpoint is accepted only after every replayed
update agrees exactly with the original numerical metrics and episode counts.
"""
from __future__ import annotations
import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone, timedelta
import hashlib
import json
import math
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys
import time
from types import SimpleNamespace


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    for attempt in range(12):
        try:
            temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n', encoding='utf-8')
            temporary.replace(path)
            return
        except PermissionError:
            if attempt == 11:
                raise
            time.sleep(min(.05 * 2 ** attempt, 1.))


def atomic_torch(path, value):
    import torch
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    for attempt in range(12):
        try:
            torch.save(value, temporary)
            temporary.replace(path)
            return
        except PermissionError:
            if attempt == 11:
                raise
            time.sleep(min(.05 * 2 ** attempt, 1.))


def read_jsonl(path):
    if not Path(path).exists():
        return []
    return [json.loads(line) for line in Path(path).read_text(encoding='utf-8').splitlines() if line.strip()]


def verify_update(expected, actual):
    keys = set(expected) - {'elapsed_seconds'}
    if not keys <= set(actual):
        raise ValueError('Missing original metric fields')
    unequal = {key: [expected[key], actual[key]] for key in keys if expected[key] != actual[key]}
    if unequal:
        raise ValueError(f'Reconstruction diverged at update {expected.get("update")}: {unequal}')


def paired_matrix(rows, pairs, seed_start):
    import numpy as np
    seen = {}
    for row in rows:
        key = (row['seed'], row['candidate_team'])
        if key in seen:
            raise ValueError('Duplicate paired game')
        if row['result'] not in ('win', 'loss', 'draw'):
            raise ValueError('Invalid game result')
        seen[key] = float(row['result'] == 'win')
    expected = {(seed_start + k, team) for k in range(pairs) for team in (0, 1)}
    if set(seen) != expected:
        raise ValueError('Incomplete or unexpected paired games')
    return np.array([(seen[(seed_start + k, 0)] + seen[(seed_start + k, 1)]) / 2
                     for k in range(pairs)], dtype=float)


def bootstrap_mean(matrix, samples=3000):
    """Crossed resampling of training seeds and paired game seeds; never individual seats."""
    import numpy as np
    matrix = np.asarray(matrix, dtype=float)
    if matrix.ndim != 2 or not all(matrix.shape):
        raise ValueError('Expected training-seed by paired-game matrix')
    rng = np.random.default_rng(127881)
    estimates = []
    for _ in range(samples):
        training = rng.integers(matrix.shape[0], size=matrix.shape[0])
        games = rng.integers(matrix.shape[1], size=matrix.shape[1])
        estimates.append(float(matrix[training][:, games].mean()))
    return {'mean': float(matrix.mean()),
            'ci95': [float(x) for x in np.quantile(estimates, [.025, .975])],
            'training_seeds': matrix.shape[0], 'seed_pairs_per_training_seed': matrix.shape[1]}


def configure_frozen(reference, run_name):
    settings = json.loads((reference / run_name / 'config.json').read_text(encoding='utf-8'))
    snapshot = reference / 'source_snapshot'
    for name, expected in settings['source_sha256'].items():
        if digest(snapshot / name) != expected:
            raise ValueError('Frozen source mismatch: ' + name)
    sys.path.insert(0, str(snapshot))
    import experiments.training.train_mappo as frozen
    if not Path(frozen.__file__).resolve().is_relative_to(snapshot.resolve()):
        raise RuntimeError('Worker did not import the frozen reference source')
    return settings, frozen


def evaluate_checkpoint(path, output, pairs, seed_start):
    """Independent evaluation, per-seed-pair resume; preserves every training RNG."""
    import numpy as np
    import torch
    from sgs2v2.engine import Game
    from sgs2v2.agents.probability.agent import HeuristicAgent
    from sgs2v2.agents.mappo.features import encode_observation, encode_actions
    from sgs2v2.agents.mappo.networks import Actor, distribution
    expected_hash = digest(path)
    output.mkdir(parents=True, exist_ok=True)
    manifest = {'checkpoint_sha256': expected_hash, 'pairs': pairs, 'seed_start': seed_start,
                'opponent': 'balanced', 'deployment': 'greedy', 'win_reward': 'win=1,loss=draw=0'}
    config_path = output / 'config.json'
    if config_path.exists() and json.loads(config_path.read_text()) != manifest:
        raise ValueError('Evaluation checkpoint/config changed')
    atomic_json(config_path, manifest)
    states = random.getstate(), np.random.get_state(), torch.get_rng_state()
    tick = time.perf_counter()
    rows = read_jsonl(output / 'games.jsonl')
    original_rows = len(rows)
    try:
        payload = torch.load(path, map_location='cpu', weights_only=True)
        actor = Actor(payload['hidden'])
        actor.load_state_dict(payload['actor'])
        actor.eval()
        rival = HeuristicAgent()
        existing = {(r['seed'], r['candidate_team']) for r in rows}
        if len(existing) != len(rows):
            raise ValueError('Duplicate saved game')
        for k in range(pairs):
            for team in (0, 1):
                if (seed_start + k, team) in existing:
                    continue
                game = Game(seed_start + k)
                decisions = 0
                game_tick = time.perf_counter()
                with torch.no_grad():
                    while not game.terminal:
                        observation = game.observe(game.current)
                        if game.players[game.current]['team'] == team:
                            dist = distribution(actor, [encode_observation(observation)],
                                                [encode_actions(observation)], 'cpu')
                            action = observation['legal_actions'][int(dist.logits.argmax(-1).item())]
                        else:
                            action = rival.choose_action(observation)
                        game.step(action)
                        decisions += 1
                        if decisions > 10000:
                            raise RuntimeError('Evaluation safety cap; not counted as a draw')
                result = 'draw' if game.winner is None else 'win' if game.winner == team else 'loss'
                row = {'seed': seed_start + k, 'candidate_team': team, 'result': result,
                       'turns': game.turn_count, 'decisions': decisions,
                       'elapsed_seconds': time.perf_counter() - game_tick}
                with (output / 'games.jsonl').open('a', encoding='utf-8') as log:
                    log.write(json.dumps(row) + '\n')
                rows.append(row)
            if (k + 1) % 25 == 0:
                atomic_json(output / 'progress.json', {'games': len(rows), 'target_games': pairs * 2})
        values = paired_matrix(rows, pairs, seed_start)
        result = bootstrap_mean(values[None, :])
        result.update(games=len(rows), wins=sum(r['result'] == 'win' for r in rows),
                      draws=sum(r['result'] == 'draw' for r in rows),
                      evaluation_game_seconds=sum(r['elapsed_seconds'] for r in rows),
                      elapsed_seconds_this_session=time.perf_counter() - tick,
                      resumed_games=original_rows, checkpoint_sha256=expected_hash)
        atomic_json(output / 'summary.json', result)
        return result
    finally:
        random.setstate(states[0])
        np.random.set_state(states[1])
        torch.set_rng_state(states[2])


def worker(args):
    reference, out = args.reference.resolve(), args.out.resolve()
    source_run = reference / args.run
    run = out / args.run
    run.mkdir(parents=True, exist_ok=True)
    lock = run / 'worker.lock'
    with lock.open('x', encoding='utf-8') as handle:
        handle.write(str(os.getpid()))
    state = {'status': 'starting', 'pid': os.getpid(), 'run': args.run, 'verified_updates': 0}
    def status(**extra):
        state.update(extra)
        atomic_json(run / 'status.json', state)
    try:
        settings, training = configure_frozen(reference, args.run)
        import numpy as np
        import torch
        from sgs2v2.agents.mappo.features import FEATURE_VERSION
        config = settings['config']
        torch.set_num_threads(config['threads'])
        torch.use_deterministic_algorithms(True)
        stride = config['n_envs'] * config['horizon']
        milestones = sorted({math.ceil(n / stride) * stride for n in args.milestones})
        reference_target = json.loads((source_run / 'status.json').read_text())['target_steps']
        final_step = math.ceil(reference_target / stride) * stride
        if milestones[-1] > final_step:
            raise ValueError('Milestone exceeds reference training budget')
        metadata = {**settings['metadata'], 'feature_version': FEATURE_VERSION}
        timings = {'collection_seconds': 0., 'optimization_seconds': 0., 'checkpoint_seconds': 0.,
                   'evaluation_seconds': 0., 'initialization_seconds': 0.}
        status(status='preparing', source_sha256=settings['source_sha256'], target_steps=milestones[-1])
        # Evaluate the original endpoint first when available. Never copy a moving checkpoint.
        def final_endpoint():
            original_status = json.loads((source_run / 'status.json').read_text())
            if original_status['status'] != 'complete':
                return False
            dest = run / f'actor_{final_step:07d}.pt'
            if not dest.exists():
                source = source_run / 'actor_latest.pt'
                saved = torch.load(source, map_location='cpu', weights_only=True)
                if saved['steps'] != final_step:
                    raise ValueError('Reference Actor is not the final checkpoint')
                shutil.copy2(source, dest)
                atomic_json(dest.with_suffix('.json'), {'origin': 'original_final_checkpoint',
                            'source_sha256': digest(source), 'steps': final_step})
            evaluate_checkpoint(dest, run / 'evaluations' / str(final_step), args.pairs, args.seed_start)
            return True
        status(status='evaluating_original_endpoint')
        tick = time.perf_counter()
        endpoint_done = final_endpoint()
        timings['evaluation_seconds'] += time.perf_counter() - tick
        initial_tick = time.perf_counter()
        random.seed(config['seed'])
        np.random.seed(config['seed'])
        torch.manual_seed(config['seed'])
        actor = training.Actor(config['hidden']).to(config['device'])
        critic = training.Critic(config['hidden']).to(config['device'])
        actor_optim = torch.optim.Adam(actor.parameters(), lr=config['learning_rate'], eps=1e-5)
        critic_optim = torch.optim.Adam(critic.parameters(), lr=config['learning_rate'], eps=1e-5)
        collector = training.Collector(config['seed'], config['n_envs'], config['critic_mode'], config['opponent'])
        steps, update = 0, 0
        resume_path = run / 'replay_state.pt'
        if resume_path.exists():
            saved = torch.load(resume_path, map_location=config['device'], weights_only=False)
            if saved['config'] != config or saved['source_sha256'] != settings['source_sha256']:
                raise ValueError('Replay resume config/source changed')
            actor.load_state_dict(saved['actor'])
            critic.load_state_dict(saved['critic'])
            actor_optim.load_state_dict(saved['actor_optimizer'])
            critic_optim.load_state_dict(saved['critic_optimizer'])
            collector, steps, update = saved['collector'], saved['steps'], saved['update']
            timings = saved['timings']
            random.setstate(saved['python_rng'])
            np.random.set_state(saved['numpy_rng'])
            torch.set_rng_state(saved['torch_rng'])
            # Cut only this replay's uncheckpointed log tail after a clean recovery.
            retained = [r for r in read_jsonl(run / 'replay_metrics.jsonl') if r['steps'] <= steps]
            (run / 'replay_metrics.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in retained))
        timings['initialization_seconds'] += time.perf_counter() - initial_tick
        expected = {r['steps']: r for r in read_jsonl(source_run / 'metrics.jsonl')}
        parameters = SimpleNamespace(**config)
        for milestone in milestones:
            if milestone < steps:
                continue
            status(status='reconstructing', steps=steps, verified_updates=update, timings=timings)
            while steps < milestone:
                tick = time.perf_counter()
                rollout = collector.collect(actor, critic, config['horizon'], config['device'])
                timings['collection_seconds'] += time.perf_counter() - tick
                tick = time.perf_counter()
                metrics = training.ppo_update(actor, critic, actor_optim, critic_optim,
                                              rollout, parameters, config['device'])
                timings['optimization_seconds'] += time.perf_counter() - tick
                steps += stride
                update += 1
                actual = {**metrics, 'steps': steps, 'update': update,
                          'completed_games': collector.completed_games,
                          'training_win_rate': collector.completed_wins / max(1, collector.completed_games)}
                if steps not in expected:
                    expected = {r['steps']: r for r in read_jsonl(source_run / 'metrics.jsonl')}
                if steps not in expected:
                    raise ValueError('Original metrics not yet available for replayed update')
                verify_update(expected[steps], actual)
                with (run / 'replay_metrics.jsonl').open('a', encoding='utf-8') as handle:
                    handle.write(json.dumps({**actual, **timings}) + '\n')
                if update % 10 == 0:
                    status(steps=steps, verified_updates=update, timings=timings)
                    print(f'{args.run} verified steps={steps}', flush=True)
            actor_path = run / f'actor_{steps:07d}.pt'
            if not actor_path.exists():
                tick = time.perf_counter()
                atomic_torch(actor_path, {**metadata, 'steps': steps, 'actor': actor.state_dict()})
                timings['checkpoint_seconds'] += time.perf_counter() - tick
                atomic_json(actor_path.with_suffix('.json'), {'origin': 'deterministic_reconstruction',
                            'verified_updates': update, 'steps': steps, 'timings': dict(timings),
                            'actor_sha256': digest(actor_path)})
            tick = time.perf_counter()
            atomic_torch(resume_path, {'config': config, 'source_sha256': settings['source_sha256'],
                         'actor': actor.state_dict(), 'critic': critic.state_dict(),
                         'actor_optimizer': actor_optim.state_dict(), 'critic_optimizer': critic_optim.state_dict(),
                         'collector': collector, 'steps': steps, 'update': update,
                         'python_rng': random.getstate(), 'numpy_rng': np.random.get_state(),
                         'torch_rng': torch.get_rng_state(), 'timings': dict(timings)})
            timings['checkpoint_seconds'] += time.perf_counter() - tick
            if steps == final_step and endpoint_done:
                original = torch.load(source_run / 'actor_latest.pt', weights_only=True, map_location='cpu')
                if any(not torch.equal(value.cpu(), original['actor'][key]) for key, value in actor.state_dict().items()):
                    raise ValueError('Endpoint Actor weights do not exactly match the reference')
            status(status='evaluating_reconstructed_checkpoint', steps=steps, verified_updates=update, timings=timings)
            tick = time.perf_counter()
            evaluate_checkpoint(actor_path, run / 'evaluations' / str(steps), args.pairs, args.seed_start)
            timings['evaluation_seconds'] += time.perf_counter() - tick
        if not endpoint_done:
            status(status='waiting_for_original_endpoint', steps=steps, verified_updates=update, timings=timings)
            while not endpoint_done:
                endpoint_done = final_endpoint()
                if not endpoint_done:
                    if json.loads((source_run / 'status.json').read_text())['status'] in ('failed', 'interrupted'):
                        raise RuntimeError('Reference training needs recovery before final testing')
                    time.sleep(10)
        status(status='complete', steps=steps, verified_updates=update, timings=timings)
    except BaseException as exc:
        status(status='failed', error=repr(exc))
        raise
    finally:
        lock.unlink(missing_ok=True)


def build_report(args, state='running'):
    import numpy as np
    out = args.out
    matrices = defaultdict(dict)
    statuses, rows = {}, []
    for run in args.runs:
        folder = out / run
        status_path = folder / 'status.json'
        statuses[run] = json.loads(status_path.read_text()) if status_path.exists() else {'status': 'queued'}
        mode = run.split('_seed')[0]
        for path in sorted((folder / 'evaluations').glob('*/summary.json')):
            summary = json.loads(path.read_text())
            steps = int(path.parent.name)
            game_rows = read_jsonl(path.parent / 'games.jsonl')
            values = paired_matrix(game_rows, args.pairs, args.seed_start)
            matrices[(mode, steps)][run] = values
            timing_path = folder / f'actor_{steps:07d}.json'
            timing = json.loads(timing_path.read_text()).get('timings') if timing_path.exists() else None
            rows.append({'run': run, 'mode': mode, 'steps': steps, **summary, 'timings': timing})
    groups = []
    for (mode, steps), values in sorted(matrices.items()):
        matrix = np.stack([v for _, v in sorted(values.items())])
        groups.append({'mode': mode, 'steps': steps, 'runs': sorted(values), **bootstrap_mean(matrix)})
    deltas = []
    for mode in ('centralized', 'local'):
        stage_values = {steps: values for (m, steps), values in matrices.items() if m == mode}
        if not stage_values:
            continue
        final = max(stage_values)
        if final < 1000000 and final not in args.milestones:
            continue
        for steps, values in sorted(stage_values.items()):
            common = sorted(values.keys() & stage_values[final].keys())
            if steps == final or not common:
                continue
            difference = np.stack([stage_values[final][run] - values[run] for run in common])
            deltas.append({'mode': mode, 'from_steps': steps, 'to_steps': final,
                           'meaning': 'later minus earlier win rate, paired by training seed and game seed',
                           **bootstrap_mean(difference)})
    report = {'status': state, 'pid': os.getpid(), 'runs': statuses, 'results': rows,
              'groups': groups, 'paired_differences': deltas,
              'completed_checkpoint_evaluations': len(rows), 'target_checkpoint_evaluations': len(args.runs) * (len(set(args.milestones)) + 1),
              'test_seed_start': args.seed_start, 'pairs_per_checkpoint': args.pairs,
              'note': 'Paired bootstrap; only 3 training seeds per mode. No convergence/equivalence claim from a CI containing zero.'}
    atomic_json(out / 'summary.json', report)
    lines = ['# Checkpoint comparison', '', f'Status: {state}',
             f'Completed checkpoint evaluations: {len(rows)}/{report["target_checkpoint_evaluations"]}', '',
             f'Each checkpoint: {args.pairs} shared holdout seed pairs, both team assignments; frozen balanced opponent.',
             'Win=1, loss=draw=0. Bootstrap resamples training seeds and paired game seeds.',
             'Intermediate checkpoints are reconstructed; every numerical update metric must exactly match the original.',
             '600k reconstruction timing is measured separately from independent evaluation and checkpoint I/O.', '',
             '| Critic | Decisions | Training seeds | Win rate | 95% interval |',
             '|---|---:|---:|---:|---:|']
    for row in groups:
        lines.append(f'| {row["mode"]} | {row["steps"]} | {row["training_seeds"]} | {row["mean"]:.1%} | '
                     f'{row["ci95"][0]:.1%} to {row["ci95"][1]:.1%} |')
    lines += ['', '| Run | Status | Verified updates | Decisions |', '|---|---|---:|---:|']
    for name, row in statuses.items():
        lines.append(f'| {name} | {row["status"]} | {row.get("verified_updates",0)} | {row.get("steps",0)} |')
    (out / 'REPORT.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    # Plot only available observations, with actual training-seed counts in the report.
    if groups:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10, 'pdf.fonttype': 42})
        fig, axes = plt.subplots(1, 2, figsize=(10, 3.7))
        for mode, color in [('centralized', '#1764ab'), ('local', '#da6b22')]:
            part = sorted([r for r in groups if r['mode'] == mode], key=lambda r:r['steps'])
            if not part:
                continue
            x = [r['steps'] / 1e6 for r in part]
            axes[0].plot(x, [r['mean'] * 100 for r in part], 'o-', color=color, label=mode.capitalize())
            axes[0].fill_between(x, [r['ci95'][0] * 100 for r in part], [r['ci95'][1] * 100 for r in part], color=color, alpha=.15)
            timed = defaultdict(list)
            for row in rows:
                if row['mode'] == mode and row['timings']:
                    t = row['timings']
                    timed[row['steps']].append((t['collection_seconds'] + t['optimization_seconds']) / 60)
            if timed:
                xx = sorted(timed)
                axes[1].plot([n / 1e6 for n in xx], [np.mean(timed[n]) for n in xx], 'o-', color=color)
        axes[0].set_ylabel('Win rate (%)')
        axes[0].set_ylim(0, 100)
        axes[0].legend(frameon=False)
        axes[1].set_ylabel('Collection + update (min)')
        for ax in axes:
            ax.set_xlabel('Training decisions (million)')
            ax.grid(alpha=.2)
            ax.spines[['top', 'right']].set_visible(False)
        fig.tight_layout()
        fig.savefig(out / 'checkpoint_comparison.png', dpi=240)
        fig.savefig(out / 'checkpoint_comparison.pdf')
        plt.close(fig)
    return report


def suite(args):
    args.out.mkdir(parents=True, exist_ok=True)
    config = {'reference': str(args.reference.resolve()), 'runs': args.runs, 'pairs': args.pairs,
              'seed_start': args.seed_start, 'milestones': args.milestones,
              'driver_sha256': digest(__file__), 'workers': args.workers,
              'started_china': datetime.now(timezone(timedelta(hours=8))).isoformat(),
              'protocol': 'reconstruct frozen training; exact per-update numerical checks; 500 independent paired games per checkpoint; no parameter search'}
    config_path = args.out / 'config.json'
    if config_path.exists():
        old = json.loads(config_path.read_text())
        config['started_china'] = old['started_china']
        if old != config:
            raise ValueError('Existing study config differs; preserve outputs and choose another directory')
    atomic_json(config_path, config)
    def launch(run):
        status_path = args.out / run / 'status.json'
        if status_path.exists() and json.loads(status_path.read_text())['status'] == 'complete':
            return run, 0
        command = [sys.executable, '-B', '-u', str(Path(__file__).resolve()), '--worker',
                   '--reference', str(args.reference.resolve()), '--out', str(args.out.resolve()), '--run', run,
                   '--pairs', str(args.pairs), '--seed-start', str(args.seed_start),
                   '--milestones', *map(str, args.milestones)]
        with (args.out / f'{run}.log').open('a', encoding='utf-8') as log:
            process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT,
                                       creationflags=subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0)
            return run, process.wait()
    lock = args.out / 'suite.lock'
    with lock.open('x') as handle:
        handle.write(str(os.getpid()))
    failures = []
    try:
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = [pool.submit(launch, run) for run in args.runs]
            while not all(f.done() for f in futures):
                report = build_report(args)
                print(f'evaluated={report["completed_checkpoint_evaluations"]}/{report["target_checkpoint_evaluations"]}', flush=True)
                time.sleep(20)
            failures = [(name, rc) for name, rc in (f.result() for f in futures) if rc]
        report = build_report(args, 'failed' if failures else 'complete')
        if failures:
            raise RuntimeError(f'Failed workers: {failures}')
        print(json.dumps(report['groups']), flush=True)
    finally:
        lock.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reference', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--runs', nargs='+', default=[f'{mode}_seed{seed}' for seed in (11,22,33) for mode in ('centralized','local')])
    parser.add_argument('--run')
    parser.add_argument('--worker', action='store_true')
    parser.add_argument('--workers', type=int, default=6)
    parser.add_argument('--pairs', type=int, default=250)
    parser.add_argument('--seed-start', type=int, default=98012300)
    parser.add_argument('--milestones', nargs='+', type=int, default=[100000,200000,400000,600000])
    args = parser.parse_args()
    if min(args.pairs,args.workers,*args.milestones) <= 0 or len(set(args.runs)) != len(args.runs):
        parser.error('Positive counts and unique runs required')
    import re
    if any(not re.fullmatch(r'(centralized|local)_seed\d+', run) for run in args.runs + ([args.run] if args.run else [])):
        parser.error('Invalid run name')
    if args.worker and not args.run:
        parser.error('--worker requires --run')
    if args.worker:
        worker(args)
    else:
        suite(args)


if __name__ == '__main__':
    main()
