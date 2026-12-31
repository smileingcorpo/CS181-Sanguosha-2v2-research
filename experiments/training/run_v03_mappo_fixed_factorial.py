"""Eight-hour full-factorial companion to the long MAPPO sweep, fixed rules only."""
from __future__ import annotations

import argparse
from itertools import combinations, product
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

from experiments.training.run_v03_mappo_fixed_tuning import COMMON, argv_for, paired_difference, read, write
from experiments.training.run_v03_mappo_fixed_wide import POLICIES, inspect_run, verify_source

FACTORS = dict(learning_rate=4.5e-4, clip=.10, entropy_final=.001)
DESIGN = {'f'+''.join(map(str,bits)): dict(zip(FACTORS,bits)) for bits in product((0,1),repeat=3)}
BASE = 'f000'
# All runs use full rollout multiples. Distinct validation, ranking and replication ranges.
STAGES = {
    'preflight': dict(seeds=[87],steps=4096,eval_every=2048,eval_pairs=3,final_pairs=4,
                      validation_seed=118000000,test_seed=118010000),
    'factorial': dict(seeds=[74],steps=393216,eval_every=65536,eval_pairs=40,final_pairs=150,
                      validation_seed=118100000,test_seed=118200000),
    'replication': dict(seeds=[84,85],steps=655360,eval_every=81920,eval_pairs=60,final_pairs=250,
                        validation_seed=118300000,test_seed=118400000),
}


def config(stage, name, seed):
    return {**COMMON, **{k:FACTORS[k] for k,v in DESIGN[name].items() if v},
            **{k:v for k,v in STAGES[stage].items() if k!='seeds'}, 'seed':seed}


def contrasts(reports, checkpoint):
    if set(reports)!=set(DESIGN):
        raise ValueError('All eight cells are required for factorial contrasts')
    factors = list(FACTORS)
    result = {}
    for order in range(1,len(factors)+1):
        for terms in combinations(factors,order):
            total = sum(reports[name]['models'][checkpoint]['wins']/reports[name]['models'][checkpoint]['games']
                        * np.prod([2*bits[k]-1 for k in terms]) for name,bits in DESIGN.items())
            result['*'.join(terms)] = float(200*total/len(DESIGN))
    return result


def select_challenger(reports):
    return max((n for n in DESIGN if n!=BASE),key=lambda n:reports[n]['models']['validation_selected']['wins'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--hours',type=float,default=8.)
    args = parser.parse_args()
    if not 0 < args.hours <= 24:
        parser.error('--hours must be positive and at most 24 per session')
    root = args.out.resolve()
    snapshot = Path(__file__).resolve().parents[2]
    root.mkdir(parents=True,exist_ok=True)
    (root/'logs').mkdir(exist_ok=True)
    plan = dict(common=COMMON,factors=FACTORS,design=DESIGN,stages=STAGES,
        selection='Highest validation-selected ranking wins among nonbaseline cells; ties by design order',
        primary='Validation-selected replication win rate; terminal checkpoint reported separately',
        source_sha256=verify_source(snapshot))
    lock = root/'queue.lock'
    with lock.open('x',encoding='ascii') as f:
        f.write(str(os.getpid()))
    deadline = time.monotonic()+args.hours*3600
    done = []
    active = {}

    def status(state, **extra):
        write(root/'queue_status.json',dict(status=state,pid=os.getpid(),session_hours=args.hours,
            remaining_seconds=max(0,round(deadline-time.monotonic())),completed_runs=done,**active,**extra))

    def read_run(stage,name,seed,folder):
        return inspect_run(folder,stage,name,seed,cfg=config(stage,name,seed))

    def run(stage,name,seed):
        folder = root/'training'/stage/name/f'seed_{seed}'
        state = folder/'status.json'
        label = f'{stage}_{name}_{seed}'
        active.update(stage=stage,config=name,seed=seed,run_path=str(folder))
        if not state.exists() or read(state)['status']!='complete':
            # Reserve time to checkpoint and exit. The trainer checks the budget between rollouts.
            remaining = deadline-time.monotonic()-60
            if remaining<90:
                raise TimeoutError('Not enough session time to start another model')
            cmd = [sys.executable,'-u','-B','-m','experiments.training.train_mappo',
                '--out',str(folder),*argv_for(config(stage,name,seed)),'--max-hours',str(remaining/3600)]
            if (folder/'latest.pt').exists():
                cmd.append('--resume')
            status('running')
            write(root/'logs'/f'{label}.command.json',dict(cwd=str(snapshot),command=cmd))
            with (root/'logs'/f'{label}.log').open('a',encoding='utf-8') as log:
                subprocess.run(cmd,cwd=snapshot,stdout=log,stderr=subprocess.STDOUT,check=True,
                    env=dict(os.environ,OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',PYTHONUTF8='1'),
                    creationflags=subprocess.CREATE_NO_WINDOW if os.name=='nt' else 0)
        if read(state)['status']=='time_limit':
            raise TimeoutError('Training session limit reached; full checkpoint retained')
        result = read_run(stage,name,seed,folder)
        done.append(label)
        return result

    try:
        manifest = root/'manifest.json'
        if manifest.is_file():
            if read(manifest)!=plan:
                raise ValueError('Resume requires the original frozen manifest')
        else:
            if (root/'training').exists():
                raise ValueError('Existing training output has no manifest')
            write(manifest,plan)
        run('preflight','f111',87)
        factorial = {}
        for name in DESIGN:
            _,record = run('factorial',name,74)
            factorial[name] = record
            write(root/'factorial_partial.json',dict(completed_cells=len(factorial),target=8,configurations=factorial))
        candidate = select_challenger(factorial)
        selection = dict(challenger=candidate, configurations=factorial,
            effects_pp={p:contrasts(factorial,p) for p in POLICIES})
        selected_file = root/'factorial_results.json'
        if selected_file.exists() and read(selected_file)!=selection:
            raise ValueError('Frozen factorial results changed')
        write(selected_file,selection)
        arrays, models = {n:[] for n in (BASE,candidate)}, {n:[] for n in (BASE,candidate)}
        for seed in STAGES['replication']['seeds']:
            for name in (BASE,candidate):
                scores, record = run('replication',name,seed)
                arrays[name].append(scores)
                models[name].append(record)
                write(root/'replication_partial.json',dict(challenger=candidate,models=models))
        if verify_source(snapshot)!=plan['source_sha256']:
            raise ValueError('Frozen source changed during execution')
        comparisons = {}
        for label in POLICIES:
            a,b = (np.stack([d[label] for d in arrays[n]]) for n in (BASE,candidate))
            comparisons[label]=dict(base_wins=int(a.sum()),tuned_wins=int(b.sum()),games_per_variant=a.size,
                                   **paired_difference(a,b))
        write(root/'results.json',dict(challenger=candidate,models=models,comparisons=comparisons,
            limitation='Two replication training seeds; intervals are exploratory for seed generalization.'))
        active.clear()
        status('complete',challenger=candidate)
    except TimeoutError as exc:
        status('time_limit',detail=str(exc))
    except BaseException as exc:
        status('failed',error=repr(exc))
        raise
    finally:
        lock.unlink(missing_ok=True)


if __name__=='__main__':
    main()
