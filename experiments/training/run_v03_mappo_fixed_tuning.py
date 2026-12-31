"""Two-stage v0.3 MAPPO hyperparameter comparison against fixed rules only."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

VARIANTS = {
    'baseline': {},
    'lower_lr': {'learning_rate': 1.5e-4},
    'entropy_decay': {'entropy_final': .001},
    'longer_credit': {'gae_lambda': .98},
}
COMMON = dict(ruleset='v0.3', target_context=True, critic_mode='centralized', opponent='fixed',
              device='cpu', threads=1, n_envs=8, horizon=128, hidden=128, epochs=4,
              minibatch=256, learning_rate=3e-4, clip=.2, entropy=.01, gamma=1.,
              gae_lambda=.95, target_kl=.03, validation_opponents=['fixed'],
              final_opponents=['fixed'], save_best_validation=True, archive_full=True,
              save_evaluation_rows=True)
STAGES = {
    'preflight': dict(seeds=[77], steps=2048, eval_every=1024, eval_pairs=2, final_pairs=3,
                      validation_seed=115900000, test_seed=115910000),
    'screen': dict(seeds=[11,22], steps=200704, eval_every=50000, eval_pairs=40, final_pairs=100,
                   validation_seed=115100000, test_seed=115200000),
    'confirm': dict(seeds=[44,55,66], steps=1000448, eval_every=50000, eval_pairs=60, final_pairs=200,
                    validation_seed=115300000, test_seed=115400000),
}
OUTCOMES = {'win': 1., 'draw': .5, 'loss': 0.}


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def write(path, data):
    tmp = path.with_suffix('.tmp.json')
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False)+'\n', encoding='utf-8')
    tmp.replace(path)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def protocol(snapshot):
    files = [p for folder in ('experiments','sgs2v2') for p in (snapshot/folder).rglob('*.py')]
    return dict(common=COMMON, variants=VARIANTS, stages=STAGES,
                criterion='highest screen win count among challengers; declaration order breaks ties',
                source_sha256={p.relative_to(snapshot).as_posix():digest(p) for p in sorted(files)})


def settings(stage, variant, seed):
    return {**COMMON, **VARIANTS[variant], **{k:v for k,v in STAGES[stage].items() if k != 'seeds'}, 'seed':seed}


def argv_for(settings):
    result = []
    for key, value in settings.items():
        flag = '--'+key.replace('_','-')
        if value is True:
            result.append(flag)
        else:
            result.extend([flag, *map(str,value)] if isinstance(value,list) else [flag,str(value)])
    return result


def result_rows(report, start, pairs):
    if report['split'] != 'test' or report['selection_split'] != 'validation_only':
        raise ValueError('Unexpected checkpoint selection or evaluation split')
    [result] = report['results']
    if (result['opponent'], result['ruleset'], result['deterministic']) != ('fixed','v0.3',True):
        raise ValueError('Unexpected evaluation opponent, rules or policy mode')
    expected = [(s,t) for s in range(start,start+pairs) for t in (0,1)]
    rows = sorted(result['rows'], key=lambda r:(r['seed'],r['candidate_team']))
    if [(r['seed'],r['candidate_team']) for r in rows] != expected or result['games'] != 2*pairs:
        raise ValueError('Missing, duplicate, or invalid swapped-team rows')
    for r in rows:
        if r['result'] not in OUTCOMES or r['score'] != OUTCOMES[r['result']]:
            raise ValueError('Invalid game outcome')
    count = Counter(r['result'] for r in rows)
    if tuple(count[k] for k in OUTCOMES) != (result['wins'],result['draws'],result['losses']):
        raise ValueError('Outcome counts do not match rows')
    return rows


def collect(root, stage, variant):
    cfg = STAGES[stage]
    model_records, matrices = {}, []
    for seed in cfg['seeds']:
        folder = root/'training'/stage/variant/f'seed_{seed}'
        model = folder/'actor_best_validation.pt'
        status = read(folder/'status.json')
        saved = read(folder/'config.json')
        requested = {k:v for k,v in settings(stage,variant,seed).items() if k!='steps'}
        if (status['status'],status['steps'],status['seed']) != ('complete',cfg['steps'],seed):
            raise ValueError(f'Incomplete or unexpected training run: {folder}')
        if any(saved['config'].get(k)!=v for k,v in requested.items()):
            raise ValueError(f'Training configuration mismatch: {folder}')
        evaluation = read(folder/'best_validation_evaluation.json')
        rows = result_rows(evaluation,cfg['test_seed'],cfg['final_pairs'])
        matrices.append(np.array([r['result']=='win' for r in rows]).reshape(-1,2))
        count = Counter(r['result'] for r in rows)
        model_records[str(seed)] = dict(steps=evaluation['steps'], sha256=digest(model),
            games=len(rows), wins=count['win'], draws=count['draw'], losses=count['loss'])
    wins = np.stack(matrices)
    games = wins.size
    win_count = int(wins.sum())
    return wins, dict(games=games,wins=win_count,win_rate=win_count/games,models=model_records)


def challenger(screen):
    return max((v for v in VARIANTS if v!='baseline'), key=lambda v:screen[v]['wins'])


def paired_difference(control, tuned, reps=6000):
    if control.shape != tuned.shape or control.ndim!=3 or control.shape[2]!=2:
        raise ValueError('Unaligned training and deck pairs')
    differences = tuned.mean(axis=2) - control.mean(axis=2)
    n_train,n_deck = differences.shape
    rng = np.random.default_rng(115400000)
    train = rng.integers(n_train,size=(reps,n_train,1))
    deck = rng.integers(n_deck,size=(reps,1,n_deck))
    draw = differences[train,deck].mean(axis=(1,2))
    return dict(difference_pp=float(differences.mean()*100),
                paired_95_ci_pp=(np.quantile(draw,[.025,.975])*100).tolist(),
                difference_pp_by_training_seed=(differences.mean(axis=1)*100).tolist())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--smoke-only', action='store_true')
    args = p.parse_args()
    root = args.out.resolve()
    snapshot = Path(__file__).resolve().parents[2]
    root.mkdir(parents=True,exist_ok=True)
    (root/'logs').mkdir(exist_ok=True)
    plan = protocol(snapshot)
    plan['smoke_only'] = args.smoke_only
    lock = root/'queue.lock'
    with lock.open('x',encoding='ascii') as f:
        f.write(str(os.getpid()))
    done = []

    def status(state, **extra):
        write(root/'queue_status.json',dict(status=state,pid=os.getpid(),completed_runs=done,**extra))

    def train(stage, names):
        for seed in STAGES[stage]['seeds']:
            for variant in names:
                folder = root/'training'/stage/variant/f'seed_{seed}'
                label = f'{stage}_{variant}_{seed}'
                stat = folder/'status.json'
                if not stat.exists() or read(stat)['status'] != 'complete':
                    cmd = [sys.executable,'-u','-B','-m','experiments.training.train_mappo',
                           '--out',str(folder),*argv_for(settings(stage,variant,seed))]
                    if (folder/'latest.pt').is_file():
                        cmd.append('--resume')
                    status('running',stage=stage,variant=variant,seed=seed,run_path=str(folder))
                    log = root/'logs'/f'{label}.log'
                    write(log.with_suffix('.command.json'),dict(command=cmd,cwd=str(snapshot)))
                    with log.open('a',encoding='utf-8') as stream:
                        subprocess.run(cmd,cwd=snapshot,stdout=stream,stderr=subprocess.STDOUT,check=True,
                           env=dict(os.environ,OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',PYTHONUTF8='1'),
                           creationflags=subprocess.CREATE_NO_WINDOW if os.name=='nt' else 0)
                done.append(label)
        return {variant:collect(root,stage,variant) for variant in names}

    try:
        manifest = root/'manifest.json'
        if manifest.exists() and read(manifest) != plan:
            raise ValueError('Manifest differs; use a fresh directory or the original snapshot')
        if not manifest.exists():
            if (root/'training').exists():
                raise ValueError('Refusing to adopt training outputs without a manifest')
            write(manifest,plan)
        pre = train('preflight',list(VARIANTS))
        write(root/'preflight_results.json',{v:r for v,(_,r) in pre.items()})
        if args.smoke_only:
            status('complete',stage='preflight')
            return
        short = train('screen',list(VARIANTS))
        screen = {v:r for v,(_,r) in short.items()}
        selected = challenger(screen)
        selection = dict(challenger=selected,screen=screen,
                         screen_difference_pp=100*(screen[selected]['win_rate']-screen['baseline']['win_rate']))
        selection_file = root/'screen_results.json'
        if selection_file.exists() and read(selection_file) != selection:
            raise ValueError('Previously frozen selection differs')
        write(selection_file,selection)
        outcome = train('confirm',('baseline',selected))
        if protocol(snapshot)['source_sha256']!=plan['source_sha256']:
            raise RuntimeError('Source changed during experiment')
        control, control_report = outcome['baseline']
        tuned, tuned_report = outcome[selected]
        write(root/'results.json',dict(opponent='fixed',ruleset='v0.3',selected_challenger=selected,
            baseline=control_report,tuned=tuned_report,**paired_difference(control,tuned)))
        status('complete',stage='confirm',selected_challenger=selected)
    except BaseException as exc:
        status('failed',error=repr(exc))
        raise
    finally:
        lock.unlink(missing_ok=True)


if __name__ == '__main__':
    main()
