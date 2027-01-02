"""Complete a 2^3 MAPPO design around the strongest wide-sweep settings."""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from itertools import combinations, product
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

from experiments.training.run_v03_mappo_fixed_tuning import COMMON, argv_for, digest, paired_difference, read, result_rows, write
from experiments.training.run_v03_mappo_fixed_wide import (
    METRICS, POLICIES, STAGES as WIDE_STAGES, VARIANTS as WIDE_VARIANTS, read_jsonl, run_folder, verify_source,
)

FACTORS = {key: WIDE_VARIANTS[key] for key in ('larger_minibatch', 'higher_entropy', 'lr_decay')}
DESIGN = {'c'+''.join(map(str,bits)): dict(zip(FACTORS,bits)) for bits in product((0,1),repeat=3)}
REUSE = {'c000':'baseline', 'c001':'lr_decay', 'c010':'higher_entropy', 'c100':'larger_minibatch'}
CANDIDATES = tuple(n for n in DESIGN if n not in REUSE)
BASE, SINGLE = 'c000', 'c100'
STAGES = {
    'preflight': dict(seeds=[98], steps=3072, eval_every=2048, eval_pairs=2, final_pairs=3,
                      validation_seed=119900000, test_seed=119910000),
    'sweep': WIDE_STAGES['sweep'],
    'confirm': dict(seeds=[91,92,93], steps=WIDE_STAGES['confirm']['steps'], eval_every=100000,
                    eval_pairs=60, final_pairs=250, validation_seed=119100000, test_seed=119200000),
}


def settings(stage, name, seed):
    overrides = {k:v for factor, on in DESIGN[name].items() if on for k,v in FACTORS[factor].items()}
    return {**COMMON, **overrides, **{k:v for k,v in STAGES[stage].items() if k != 'seeds'}, 'seed':seed}


def inspect_run(folder, seed, cfg):
    """Validate against explicit combination settings, independent of snapshot runner version."""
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


def select_challenger(records):
    return max(CANDIDATES, key=lambda n: sum(r['models']['validation_selected']['wins'] for r in records[n]))


def factorial_effects(results, label):
    return {'*'.join(terms): sum(results[n][label]['win_rate'] *
                int(np.prod([2*bits[k]-1 for k in terms])) for n,bits in DESIGN.items()) * 200 / len(DESIGN)
            for order in range(1,len(FACTORS)+1) for terms in combinations(FACTORS,order)}


def outcomes(data, reference):
    output = {}
    for name, items in data.items():
        output[name] = {}
        for label in POLICIES:
            scores = np.stack([m[label] for m,_ in items])
            baseline = np.stack([m[label] for m,_ in data[reference]])
            counts = {k: sum(r['models'][label][k] for _,r in items) for k in ('wins','draws','losses')}
            output[name][label] = dict(games=scores.size, win_rate=float(scores.mean()), **counts,
                                       **paired_difference(baseline,scores))
    return output


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--wide',type=Path,required=True,help='Original, completed wide sweep or its running confirm queue')
    p.add_argument('--workers',type=int,default=2)
    p.add_argument('--preflight-only',action='store_true')
    p.add_argument('--deadline-epoch',type=float,required=True,help='Absolute UTC epoch seconds; preserve when resuming this time window')
    args = p.parse_args()
    deadline = time.monotonic() + args.deadline_epoch - time.time()

    def remaining():
        return deadline-time.monotonic()

    snapshot = Path(__file__).resolve().parents[2]
    root, wide = args.out.resolve(), args.wide.resolve()
    if args.workers < 1 or root == wide or wide in root.parents or root in wide.parents:
        p.error('Separate output directories and a positive worker count are required')
    root.mkdir(parents=True,exist_ok=True)
    (root/'logs').mkdir(exist_ok=True)
    source = verify_source(snapshot)
    original = read(wide/'manifest.json')
    if (original['common'] != COMMON or original['stages']['sweep'] != STAGES['sweep'] or
            any(source.get(k) != v for k,v in original['source_sha256'].items())):
        raise ValueError('Original sweep must share its protocol and byte-identical training code')
    wide_results = read(wide/'sweep_results.json')
    if wide_results['challenger'] != REUSE[SINGLE]:
        raise ValueError('Unexpected single-parameter winner in original sweep')
    reuse = {n:wide_results['configurations'][alias]['runs'] for n,alias in REUSE.items()}
    plan = dict(common=COMMON, stages=STAGES, factors=FACTORS, design=DESIGN, wide=str(wide),
                reused_singletons=REUSE, reused_runs=reuse, source_sha256=source,
                selection='Highest validation-selected wins among multi-factor cells; ties by cell code',
                primary='Validation-selected win-rate difference vs larger minibatch; baseline secondary')
    lock = root/'queue.lock'
    with lock.open('x',encoding='ascii') as f:
        f.write(str(os.getpid()))
    complete = []

    def status(state, **extra):
        write(root/'queue_status.json',dict(status=state,pid=os.getpid(),remaining_seconds=max(0,round(remaining())),completed_runs=complete,**extra))

    def train(stage,name,seed):
        folder = run_folder(root,stage,name,seed)
        state = folder/'status.json'
        cfg = settings(stage,name,seed)
        if not state.is_file() or read(state)['status'] != 'complete':
            if remaining() < 360:
                return None
            cmd = [sys.executable,'-u','-B','-m','experiments.training.train_mappo','--out',str(folder),*argv_for(cfg),'--max-hours',str((remaining()-300)/3600)]
            if (folder/'latest.pt').is_file():
                cmd.append('--resume')
            log = root/'logs'/f'{stage}_{name}_{seed}.log'
            write(log.with_suffix('.command.json'),dict(command=cmd,cwd=str(snapshot)))
            with log.open('a',encoding='utf-8') as f:
                try:
                    subprocess.run(cmd,cwd=snapshot,stdout=f,stderr=subprocess.STDOUT,check=True,
                        env=dict(os.environ,OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',PYTHONUTF8='1'),
                        creationflags=subprocess.CREATE_NO_WINDOW if os.name=='nt' else 0,
                        timeout=max(1,remaining()-30))
                except subprocess.TimeoutExpired:
                    return None
            if read(state)['status'] == 'time_limit':
                return None
        return inspect_run(folder,seed,cfg)

    def stage(stage_name, names, workers, **extra):
        seeds = STAGES[stage_name]['seeds']
        schedule = iter((n,s) for s in seeds for n in names)
        total = len(seeds)*len(names)
        records, pending = {}, {}
        budget_hit = False
        with ThreadPoolExecutor(max_workers=workers) as pool:
            while True:
                while len(pending) < workers and not budget_hit:
                    item = next(schedule,None)
                    if item is None:
                        break
                    pending[pool.submit(train,stage_name,*item)] = item
                status('running',stage=stage_name,done=len(records),target=total,active=[
                    dict(variant=n,seed=s,run_path=str(run_folder(root,stage_name,n,s)))
                    for n,s in pending.values()],**extra)
                if not pending:
                    break
                finished,_ = wait(pending,return_when=FIRST_COMPLETED)
                for future in finished:
                    n,s = pending.pop(future)
                    outcome = future.result()
                    if outcome is None:
                        budget_hit = True
                        continue
                    records[n,s] = outcome
                    complete.append(f'{stage_name}_{n}_{s}')
                write(root/f'{stage_name}_partial.json',dict(done=len(records),target=total,
                    runs={f'{n}_{s}':r for (n,s),(_,r) in records.items()},**extra))
        if len(records) != total:
            status('time_limit',stage=stage_name,done=len(records),target=total,**extra)
            raise TimeoutError('Session budget reached; no partial runs used for ranking')
        return {n:[records[n,s] for s in seeds] for n in names}

    try:
        manifest = root/'manifest.json'
        if manifest.is_file():
            if read(manifest) != plan:
                raise ValueError('Resume requires the original frozen manifest')
        else:
            if (root/'training').exists():
                raise ValueError('Cannot adopt existing runs without a manifest')
            write(manifest,plan)
        stage('preflight',('c111',),1)
        if args.preflight_only:
            status('preflight_complete')
            return
        controls = {}
        for name, alias in REUSE.items():
            items = [inspect_run(run_folder(wide,'sweep',alias,s),s,settings('sweep',name,s))
                     for s in STAGES['sweep']['seeds']]
            if [r for _,r in items] != reuse[name]:
                raise ValueError(f'Original sweep results changed: {name}')
            controls[name] = items
        merged = controls | stage('sweep',CANDIDATES,args.workers)
        records = {n:[r for _,r in items] for n,items in merged.items()}
        candidate = select_challenger(records)
        summary = outcomes(merged,BASE)
        ranking = dict(challenger=candidate,records=records,results=summary,
                       effects_pp={label:factorial_effects(summary,label) for label in POLICIES})
        selection = root/'sweep_results.json'
        if selection.exists() and read(selection) != ranking:
            raise ValueError('Frozen ranking changed')
        write(selection,ranking)
        confirmation = stage('confirm',(BASE,SINGLE,candidate),args.workers,challenger=candidate)
        if verify_source(snapshot) != source:
            raise ValueError('Source changed during execution')
        write(root/'results.json',dict(challenger=candidate,primary_reference=SINGLE,
            training_seeds=STAGES['confirm']['seeds'],records={n:[r for _,r in xs] for n,xs in confirmation.items()},
            versus_single=outcomes(confirmation,SINGLE),versus_baseline=outcomes(confirmation,BASE)))
        status('complete',stage='confirm',done=9,target=9,challenger=candidate)
    except TimeoutError:
        pass
    except BaseException as exc:
        status('failed',error=repr(exc))
        raise
    finally:
        lock.unlink(missing_ok=True)


if __name__ == '__main__':
    main()
