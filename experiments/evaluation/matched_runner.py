"""Checkpointed matched-game execution shared by the new research experiments."""
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
from collections import Counter, defaultdict
import hashlib
import json
import os
from pathlib import Path
import random
import time


def atomic_json(path, data):
    path=Path(path);temp=path.with_suffix(path.suffix+'.tmp')
    temp.write_text(json.dumps(data,indent=2,allow_nan=False),encoding='utf-8');temp.replace(path)


def job_id(job):
    return hashlib.sha256(json.dumps(job,sort_keys=True).encode()).hexdigest()[:24]


def summarize(rows, intervals=False):
    n=len(rows);c=Counter(r['result'] for r in rows)
    pairs=defaultdict(list)
    for row in rows:pairs[row['seed']].append(row)
    complete=[pair for pair in pairs.values() if len(pair)==2 and {r['candidate_team'] for r in pair}=={0,1}]
    result={'games':n,'wins':c['win'],'draws':c['draw'],'losses':c['loss'],
            'win_rate':c['win']/n if n else None,'score_rate':sum(r['score'] for r in rows)/n if n else None,
            'complete_seed_pairs':len(complete),'paired_win_95_ci':None,
            'seconds_per_candidate_decision':sum(r['candidate_seconds'] for r in rows)/max(1,sum(r['candidate_decisions'] for r in rows))}
    if intervals and len(complete)>=2 and len(complete)*2==n:
        rng=random.Random(712919)
        values=[sum(r['result']=='win' for r in pair)/2 for pair in complete]
        samples=sorted(sum(rng.choice(values) for _ in values)/len(values) for _ in range(3000))
        result['paired_win_95_ci']=[samples[75],samples[2924]]
    return result


def run_matched(out, config, jobs, worker, workers=2, resume=False):
    out=Path(out).resolve();out.mkdir(parents=True,exist_ok=True)
    root=Path(__file__).resolve().parents[2]
    paths=sorted([*root.joinpath('sgs2v2').rglob('*.py'),*root.joinpath('experiments').rglob('*.py')])
    provenance={p.relative_to(root).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    settings={'config':config,'source_sha256':provenance,'execution_order':'seeded shuffle v1'}
    jobs=list(jobs)
    random.Random(config.get('seed',0)^0x711E).shuffle(jobs)
    if (out/'config.json').exists():
        if not resume or json.loads((out/'config.json').read_text()) != settings:
            raise ValueError('Existing output requires --resume and identical source/config')
    else:atomic_json(out/'config.json',settings)
    expected={job_id(j):j for j in jobs}
    if len(expected)!=len(jobs):raise ValueError('Duplicate jobs')
    lock=out/'runner.lock'
    with lock.open('x',encoding='utf-8') as f:f.write(str(os.getpid()))
    (out/'games').mkdir(exist_ok=True)
    rows=[];done=set()
    status='running';started=time.perf_counter()
    def save():
        groups=defaultdict(list)
        for row in rows:groups[row['group']].append(row)
        summaries={name:summarize(part,status=='complete') for name,part in sorted(groups.items())}
        payload={'status':status,'completed_games':len(rows),'target_games':len(jobs),
                 'elapsed_seconds_this_session':time.perf_counter()-started,'summaries':summaries}
        atomic_json(out/'summary.json',payload)
        lines=['# Matched research benchmark','',f'Status: {status}',f'Games: {len(rows)}/{len(jobs)}','',
               '| Profile / Opponent | Games | Wins | Draws | Win rate |','|---|---:|---:|---:|---:|']
        lines += [f"| {k} | {r['games']} | {r['wins']} | {r['draws']} | {r['win_rate']:.3f} |" for k,r in summaries.items()]
        (out/'STATUS.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    try:
        for path in (out/'games').glob('*.json'):
            row=json.loads(path.read_text())
            if row['job_id'] not in expected or row['job'] != expected[row['job_id']]:raise ValueError('Unexpected saved game')
            if row['job_id'] in done:raise ValueError('Duplicate saved game')
            rows.append(row);done.add(row['job_id'])
        remaining=iter(j for j in jobs if job_id(j) not in done)
        with ProcessPoolExecutor(max_workers=workers) as pool:
            pending={}
            def submit():
                for _ in range(max(0,workers*2-len(pending))):
                    job=next(remaining,None)
                    if job is None:return
                    pending[pool.submit(worker,job)]=job
            submit();save();last_save=time.perf_counter()
            while pending:
                completed,_=wait(pending,timeout=10,return_when=FIRST_COMPLETED)
                for future in completed:
                    job=pending.pop(future);row=future.result()
                    key=job_id(job);row.update(job_id=key,job=job)
                    if row['score'] != {'win':1.,'draw':.5,'loss':0.}[row['result']]:raise ValueError('Result/score mismatch')
                    atomic_json(out/'games'/f'{key}.json',row);rows.append(row);done.add(key)
                submit()
                if time.perf_counter()-last_save>=20:
                    save();last_save=time.perf_counter();print(f'games={len(rows)}/{len(jobs)}',flush=True)
        status='complete';save()
        return rows
    except BaseException:
        status='interrupted';save();raise
    finally:lock.unlink(missing_ok=True)
