"""Frozen, resumable MC study: correctness/timing pilot, then the fixed main study.

No device discovery, remote jobs, parameter tuning or artificial waits are used.
"""
from __future__ import annotations
import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone, timedelta
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from experiments.evaluation.monte_carlo_budget import _atomic_json, make_jobs
from experiments.evaluation.matched_runner import job_id


def china_now():
    return datetime.now(timezone(timedelta(hours=8))).isoformat()


def verify_manifest(root):
    manifest=json.loads((root/'freeze_manifest.json').read_text())
    snapshot=root/'source_snapshot'
    for name,sha in manifest['source_sha256'].items():
        if hashlib.sha256((snapshot/name).read_bytes()).hexdigest()!=sha:
            raise ValueError('Frozen source changed: '+name)
    for name,sha in manifest['models_sha256'].items():
        if hashlib.sha256((root/'models'/name).read_bytes()).hexdigest()!=sha:
            raise ValueError('Frozen model changed: '+name)
    if not Path(__file__).resolve().is_relative_to(snapshot):
        raise RuntimeError('Controller must run inside the frozen source snapshot')
    return manifest


def audit_phase(root,phase,pairs,seed,budgets,horizon):
    folder=root/phase
    expected={job_id(j):j for j in make_jobs(pairs,seed,budgets,['rule','minimax','mappo'],root/'models',horizon)}
    seen=set();groups=defaultdict(list);counts=Counter()
    for p in (folder/'games').glob('*.json'):
        row=json.loads(p.read_text());key=row['job_id']
        if key in seen or key not in expected or row['job']!=expected[key] or p.stem!=key:
            raise ValueError('Duplicate or unexpected MC evaluation job')
        if row['score']!={'win':1.,'draw':.5,'loss':0.}[row['result']]:
            raise ValueError('Invalid real-game result')
        diagnostic=row['simulation_counts']
        if diagnostic['engine_steps']!=diagnostic['choice_decisions']*row['job']['budget']:
            raise ValueError('Work budget mismatch')
        if diagnostic['simulations']!=diagnostic['terminal_simulations']+diagnostic['truncated_simulations']:
            raise ValueError('Incomplete simulation accounting')
        seen.add(key);groups[row['group']].append(row)
        counts.update({key:diagnostic[key] for key in ('engine_steps','simulations','terminal_simulations','truncated_simulations')})
    if set(expected)!=seen:raise ValueError('Phase has missing games')
    timings={}
    for group,rows in groups.items():
        pairs_by_seed=defaultdict(list)
        for row in rows:pairs_by_seed[row['seed']].append(row['candidate_team'])
        if len(rows)!=pairs*2 or len(pairs_by_seed)!=pairs or any(sorted(v)!=[0,1] for v in pairs_by_seed.values()):
            raise ValueError('Incomplete team-swap pair')
        variants=Counter(r['opponent_training_seed'] for r in rows)
        if group.endswith(' vs mappo') and variants!={11:pairs*2//3,22:pairs*2//3,33:pairs*2//3}:
            raise ValueError('Unbalanced opponent model seeds')
        timings[group]={'games':len(rows),'mean_game_seconds':sum(r['elapsed_seconds'] for r in rows)/len(rows),
                        'maximum_game_seconds':max(r['elapsed_seconds'] for r in rows)}
    result={'status':'passed','verified_china':china_now(),'games':len(seen),'seed_pairs':len(seen)//2,
            'groups':len(groups),'counts':dict(counts),'group_timings':timings}
    _atomic_json(folder/'audit.json',result)
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--workers',type=int,default=6)
    args=parser.parse_args();root=args.root.resolve()
    manifest=verify_manifest(root)
    if args.workers<=0:parser.error('workers must be positive')
    lock=root/'study.lock'
    with lock.open('x') as handle:handle.write(str(os.getpid()))
    status={'status':'running','pid':os.getpid(),'started_china':china_now(),'workers':args.workers,
            'budgets':manifest['budgets'],'horizon':manifest['horizon'],'phase':'starting',
            'pilot_target_games':108,'main_target_games':9720,'selection':'fixed before pilot; no tuning on pilot wins'}
    def save(**extra):
        status.update(extra);status['updated_china']=china_now();_atomic_json(root/'study_status.json',status)
        lines=['# Monte Carlo study','',f'Status: {status["status"]}',f'Phase: {status["phase"]}',
               f'Pilot: {status.get("pilot_completed_games",0)}/108',
               f'Main: {status.get("main_completed_games",0)}/9720',
               '','See pilot/REPORT.md and main/REPORT.md for paired evaluations.',
               'Both methods use identical simulation step caps, horizons and leaf values. Historical rollout4 remains unchanged.']
        (root/'STATUS.md').write_text('\n'.join(lines)+'\n')
    try:
        for phase,pairs,seed in [('pilot',3,105600000),('main',270,105700000)]:
            summary_path=root/phase/'summary.json'
            saved=json.loads(summary_path.read_text()) if summary_path.exists() else {}
            start=time.perf_counter()
            if saved.get('status')!='complete':
                cmd=[sys.executable,'-B','-u','-m','experiments.evaluation.monte_carlo_budget',
                     '--out',str(root/phase),'--models',str(root/'models'),'--pairs',str(pairs),
                     '--seed',str(seed),'--budgets',*map(str,manifest['budgets']),
                     '--horizon',str(manifest['horizon']),'--workers',str(args.workers),'--phase',phase,'--resume']
                with (root/f'{phase}_stdout.log').open('a') as log:
                    child=subprocess.Popen(cmd,cwd=root/'source_snapshot',stdout=log,stderr=subprocess.STDOUT,
                        creationflags=subprocess.CREATE_NO_WINDOW if os.name=='nt' else 0)
                    save(phase=phase,child_pid=child.pid,**{phase+'_completed_games':saved.get('completed_games',0)})
                    while child.poll() is None:
                        if summary_path.exists():
                            s=json.loads(summary_path.read_text())
                            save(**{phase+'_completed_games':s['completed_games']})
                        time.sleep(15)
                    if child.returncode:
                        raise RuntimeError(f'{phase} process failed, exit={child.returncode}; inspect {phase}_stdout.log')
            audit=audit_phase(root,phase,pairs,seed,manifest['budgets'],manifest['horizon'])
            save(**{phase+'_completed_games':audit['games']})
            if phase=='pilot':
                work_seconds=sum(r['mean_game_seconds']*540 for r in audit['group_timings'].values())
                estimate={'created_china':china_now(),'pilot_games':audit['games'],
                          'main_games':9720,'workers':args.workers,
                          'projected_main_hours_from_summed_game_time':work_seconds/args.workers/3600,
                          'pilot_session_seconds':time.perf_counter()-start,
                          'caution':'Rough cost projection, not a time guarantee; pilot is tiny and real game lengths vary.',
                          'budgets_changed_after_pilot':False,'main_start_gate':'All pilot jobs, budgets, paired seeds and model balance verified'}
                _atomic_json(root/'timing_projection.json',estimate)
                save(timing_projection=estimate)
        verify_manifest(root)
        save(status='complete',phase='complete',child_pid=None,finished_china=china_now())
    except BaseException as exc:
        save(status='failed',error=repr(exc))
        raise
    finally:
        lock.unlink(missing_ok=True)


if __name__=='__main__':main()
