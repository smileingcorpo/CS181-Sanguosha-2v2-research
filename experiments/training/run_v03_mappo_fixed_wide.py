"""Fixed-rule MAPPO: full-budget hyperparameter sweep and independent replication."""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

from experiments.training.run_v03_mappo_fixed_tuning import (
    COMMON, argv_for, digest, paired_difference, read, result_rows, write,
)

# Predeclared. Keep each configuration through the full sweep, regardless of its curve.
VARIANTS = {
    'baseline': {},
    'lower_lr': {'learning_rate': 1.5e-4},
    'higher_lr': {'learning_rate': 4.5e-4},
    'lr_decay': {'learning_rate_final': 7.5e-5},
    'entropy_decay': {'entropy_final': .001},
    'higher_entropy': {'entropy': .02},
    'longer_credit': {'gae_lambda': .98},
    'shorter_credit': {'gae_lambda': .90},
    'tighter_clip': {'clip': .10},
    'more_epochs': {'epochs': 8},
    'larger_minibatch': {'minibatch': 512},
    'joint_decay': {'learning_rate_final': 7.5e-5, 'entropy_final': .001},
}
SMOKE = ('baseline', 'joint_decay', 'larger_minibatch', 'more_epochs')
STAGES = {
    'preflight': dict(seeds=[79], steps=3072, eval_every=2048, eval_pairs=2, final_pairs=3,
                      validation_seed=116900000, test_seed=116910000),
    'sweep': dict(seeds=[71,72,73], steps=2000896, eval_every=100000, eval_pairs=60, final_pairs=150,
                  validation_seed=116100000, test_seed=116200000),
    'confirm': dict(seeds=[81,82,83], steps=3000320, eval_every=100000, eval_pairs=60, final_pairs=250,
                    validation_seed=116300000, test_seed=116400000),
}
METRICS = ('approx_kl', 'clip_fraction', 'entropy', 'optimization_batches', 'early_stop_kl')
POLICIES = {
    'validation_selected': ('actor_best_validation.pt', 'best_validation_evaluation.json'),
    'terminal': ('actor_latest.pt', 'final_evaluation.json'),
}


def settings(stage, variant, seed):
    return {**COMMON, **VARIANTS[variant], **{k:v for k,v in STAGES[stage].items() if k != 'seeds'}, 'seed':seed}


def verify_protocol():
    occupied, training = set(), set()
    for name, st in STAGES.items():
        seeds = set(st['seeds'])
        if training & seeds or st['steps'] % (COMMON['horizon']*COMMON['n_envs']):
            raise ValueError(f'Overlapping training seeds or incomplete rollout: {name}')
        training |= seeds
        for start, pairs in ((st['validation_seed'],st['eval_pairs']), (st['test_seed'],st['final_pairs'])):
            deck = set(range(start,start+pairs))
            if occupied & deck or len(deck) != pairs or max(deck) >= 100000000*(min(seeds)+1):
                raise ValueError(f'Invalid or overlapping evaluation seeds: {name}')
            occupied |= deck


def verify_source(snapshot):
    files = [p for folder in ('sgs2v2','experiments') for p in (snapshot/folder).rglob('*.py')]
    return {p.relative_to(snapshot).as_posix():digest(p) for p in sorted(files)}


def read_jsonl(path):
    import json
    with path.open(encoding='utf-8') as f:
        return [json.loads(line) for line in f if line.strip()]


def run_folder(root, stage, variant, seed):
    return root/'training'/stage/variant/f'seed_{seed}'


def inspect_run(folder, stage, variant, seed, *, cfg=None):
    if cfg is None:
        cfg = settings(stage,variant,seed)
    status = read(folder/'status.json')
    if (status['status'],status['steps'],status['seed']) != ('complete',cfg['steps'],seed):
        raise ValueError(f'Training not complete: {folder}')
    expected = {k:v for k,v in cfg.items() if k!='steps'}
    saved = read(folder/'config.json')['config']
    if any(saved.get(k)!=v for k,v in expected.items()) or any(saved.get(k)!=cfg.get(k) for k in ('entropy_final','learning_rate_final')):
        raise ValueError(f'Hyperparameter mismatch: {folder}')
    if ('entropy_final' in cfg or 'learning_rate_final' in cfg) and saved['schedule_total_steps'] != cfg['steps']:
        raise ValueError(f'Schedule budget mismatch: {folder}')
    first = read(folder/'initial_validation.json')
    validation = [first['results'][0] | {'steps':0}, *read_jsonl(folder/'evaluations.jsonl')]
    for r in validation:
        if r['opponent']!='fixed' or r['ruleset']!='v0.3' or r['games']!=2*cfg['eval_pairs'] or r['win_rate']!=r['wins']/r['games']:
            raise ValueError(f'Invalid validation result: {folder}')
    steps = [r['steps'] for r in validation]
    if steps!=sorted(set(steps)) or steps[-1]!=cfg['steps']:
        raise ValueError(f'Missing or repeated validation steps: {folder}')
    chosen = max(validation,key=lambda r:r['wins'])  # same first-wins rule as trainer
    metrics = read_jsonl(folder/'metrics.jsonl')
    if not metrics or metrics[-1]['steps'] != cfg['steps']:
        raise ValueError(f'Missing terminal training metrics: {folder}')
    matrices, models = {}, {}
    for label,(actor_name,test_name) in POLICIES.items():
        report = read(folder/test_name)
        if label=='terminal':
            if report.get('selection_split') is not None or report['steps']!=cfg['steps']:
                raise ValueError(f'Unexpected final checkpoint: {folder}')
            # result_rows validates the common paired evaluation schema.
            check = {**report,'selection_split':'validation_only'}
        else:
            if report['steps']!=chosen['steps']:
                raise ValueError(f'Checkpoint not chosen by validation: {folder}')
            check = report
        rows = result_rows(check,cfg['test_seed'],cfg['final_pairs'])
        counts = Counter(r['result'] for r in rows)
        matrices[label] = np.array([r['result']=='win' for r in rows],dtype=bool).reshape(-1,2)
        models[label] = dict(steps=report['steps'],sha256=digest(folder/actor_name),
            games=len(rows),wins=counts['win'],draws=counts['draw'],losses=counts['loss'])
    return matrices, dict(seed=seed, steps=cfg['steps'], models=models, selected_validation_rate=chosen['win_rate'],
        validation_curve=[dict(steps=r['steps'],win_rate=r['win_rate']) for r in validation],
        elapsed_seconds=status['elapsed_seconds'],
        optimization_batches=sum(m['optimization_batches'] for m in metrics),
        mean_update_diagnostics={k:float(np.mean([m[k] for m in metrics])) for k in METRICS})


def summarize(root, stage, names):
    report, matrices = {}, {}
    for name in names:
        runs = [inspect_run(run_folder(root,stage,name,s),stage,name,s) for s in STAGES[stage]['seeds']]
        records = [record for _,record in runs]
        report[name] = dict(runs=records, elapsed_seconds_sum=sum(r['elapsed_seconds'] for r in records),
                            optimization_batches=sum(r['optimization_batches'] for r in records))
        matrices[name] = {}
        for label in POLICIES:
            matrices[name][label] = np.stack([array[label] for array,_ in runs])
            models = [r['models'][label] for r in records]
            totals = {k:sum(m[k] for m in models) for k in ('games','wins','losses','draws')}
            report[name][label] = dict(**totals,win_rate=totals['wins']/totals['games'],
                score_rate=(totals['wins']+.5*totals['draws'])/totals['games'])
    for name in names:
        for label in POLICIES:
            report[name][label].update(paired_difference(matrices['baseline'][label],matrices[name][label]))
    return report


def select_challenger(summary):
    return max((v for v in VARIANTS if v!='baseline'), key=lambda v:summary[v]['validation_selected']['wins'])


def format_report(path, sweep, confirmation, selected):
    lines = ['# MAPPO vs fixed rules', '', f'Frozen challenger: `{selected}`', '',
        'Sweep results are exploratory and were used to select the challenger.', '',
        '| 2M configuration | Selected win rate | End win rate | Selected difference vs baseline | Optimizer minibatches |',
        '|---|---:|---:|---:|---:|']
    for name,r in sweep.items():
        val,end = r['validation_selected'],r['terminal']
        lines.append(f"| {name} | {val['win_rate']:.1%} | {end['win_rate']:.1%} | {val['difference_pp']:+.2f} pp | {r['optimization_batches']} |")
    lines += ['', '## Independent 3M replication', '',
        '| Checkpoint | Baseline | Challenger | Difference | Paired 95% interval (pp) |',
        '|---|---:|---:|---:|---:|']
    for label in POLICIES:
        base,new = confirmation['baseline'][label],confirmation[selected][label]
        low,high = new['paired_95_ci_pp']
        lines.append(f"| {label} | {base['win_rate']:.1%} | {new['win_rate']:.1%} | {new['difference_pp']:+.2f} pp | [{low:+.2f}, {high:+.2f}] |")
    path.write_text('\n'.join(lines)+'\n',encoding='utf-8')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--workers', type=int, default=2)
    p.add_argument('--wait-for', type=Path, help='Existing training queue directory; start sweep after it exits')
    args = p.parse_args()
    if args.workers < 1:
        p.error('--workers must be positive')
    verify_protocol()
    snapshot = Path(__file__).resolve().parents[2]
    root = args.out.resolve()
    root.mkdir(parents=True,exist_ok=True)
    (root/'logs').mkdir(exist_ok=True)
    old = args.wait_for.resolve() if args.wait_for else None
    if old == root:
        p.error('Cannot wait for this queue itself')
    plan = dict(common=COMMON,variants=VARIANTS,stages=STAGES,preflight=list(SMOKE),
        selection='max sweep validation-selected independent ranking wins excluding baseline; declaration order breaks ties',
        source_sha256=verify_source(snapshot))
    lock = root/'queue.lock'
    with lock.open('x',encoding='ascii') as f:
        f.write(str(os.getpid()))
    done = []

    def status(state, **extra):
        write(root/'queue_status.json',dict(status=state,pid=os.getpid(),completed_runs=done,**extra))

    def train_one(stage, name, seed):
        folder = run_folder(root,stage,name,seed)
        stat = folder/'status.json'
        if stat.is_file() and read(stat)['status']=='complete':
            return inspect_run(folder,stage,name,seed)[1]
        cmd = [sys.executable,'-u','-B','-m','experiments.training.train_mappo',
               '--out',str(folder),*argv_for(settings(stage,name,seed))]
        if (folder/'latest.pt').is_file():
            cmd.append('--resume')
        log = root/'logs'/f'{stage}_{name}_{seed}.log'
        write(log.with_suffix('.command.json'),dict(command=cmd,cwd=str(snapshot)))
        with log.open('a',encoding='utf-8') as stream:
            subprocess.run(cmd,cwd=snapshot,stdout=stream,stderr=subprocess.STDOUT,check=True,
                env=dict(os.environ,OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',PYTHONUTF8='1'),
                creationflags=subprocess.CREATE_NO_WINDOW if os.name=='nt' else 0)
        return inspect_run(folder,stage,name,seed)[1]

    def train_stage(stage, names, workers):
        queue = iter((name,seed) for seed in STAGES[stage]['seeds'] for name in names)
        records, pending = {}, {}
        target = len(names)*len(STAGES[stage]['seeds'])
        with ThreadPoolExecutor(max_workers=workers) as pool:
            def replenish():
                while len(pending) < workers:
                    item = next(queue,None)
                    if item is None:
                        break
                    name,seed = item
                    pending[pool.submit(train_one,stage,name,seed)] = (name,seed)
                status('running',stage=stage,done=len(records),target=target,active=[
                    dict(variant=n,seed=s,run_path=str(run_folder(root,stage,n,s))) for n,s in pending.values()])
            replenish()
            while pending:
                completed,_ = wait(pending,return_when=FIRST_COMPLETED)
                for task in completed:
                    name,seed = pending.pop(task)
                    key = f'{name}_{seed}'
                    records[key] = task.result()
                    done.append(f'{stage}_{key}')
                write(root/f'{stage}_partial.json',dict(done=len(records),target=target,runs=records))
                replenish()
        return summarize(root,stage,names)

    try:
        manifest = root/'manifest.json'
        if manifest.is_file() and read(manifest)!=plan:
            raise ValueError('Existing run differs from its frozen manifest')
        if not manifest.is_file():
            if (root/'training').exists():
                raise ValueError('Cannot adopt training outputs without a manifest')
            write(manifest,plan)
        train_stage('preflight',SMOKE,1)
        if old:
            while (old/'queue.lock').exists():
                prior = read(old/'queue_status.json')
                status('waiting',stage='previous_tuning',previous_status=prior['status'],previous_dir=str(old))
                time.sleep(30)
            prior = read(old/'queue_status.json')
            if prior['status'] not in ('complete','failed'):
                raise RuntimeError('Previous tuning not in a terminal state; check for interrupted or orphaned runs')
        sweep = train_stage('sweep',VARIANTS,args.workers)
        selected = select_challenger(sweep)
        selection = dict(challenger=selected,configurations=sweep)
        selection_path = root/'sweep_results.json'
        if selection_path.is_file() and read(selection_path)!=selection:
            raise ValueError('Frozen challenger or sweep report changed')
        write(selection_path,selection)
        confirm = train_stage('confirm',('baseline',selected),args.workers)
        if verify_source(snapshot)!=plan['source_sha256']:
            raise RuntimeError('Frozen source changed during experiment')
        write(root/'results.json',dict(opponent='fixed',ruleset='v0.3',challenger=selected,
                                     confirm_training_seeds=STAGES['confirm']['seeds'],confirmation=confirm))
        format_report(root/'REPORT.md',sweep,confirm,selected)
        status('complete',stage='confirm',challenger=selected)
    except BaseException as exc:
        status('failed',error=repr(exc))
        raise
    finally:
        lock.unlink(missing_ok=True)


if __name__ == '__main__':
    main()
