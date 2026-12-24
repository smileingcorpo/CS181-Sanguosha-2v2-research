"""Persisted follow-on queue: wait for MC study, train six models, then compete.

The queue never pauses/kills the earlier study or starts another device. Frozen
source/models/papers are hashed before launch and rechecked at phase boundaries.
"""
from __future__ import annotations
import argparse
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from zoneinfo import ZoneInfo
from experiments.training.train_mappo import atomic_json
from experiments.evaluation.run_monte_carlo_study import audit_phase
from experiments.evaluation.paper_baselines import make_jobs, audit, figures


def now(): return datetime.now(ZoneInfo('Asia/Shanghai')).isoformat()


def sha256(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def verify(root):
    manifest = json.loads((root/'freeze_manifest.json').read_text(encoding='utf-8'))
    for category, folder in (('source_sha256','source_snapshot'),('model_sha256','models'),('paper_sha256','papers')):
        for name,digest in manifest[category].items():
            if sha256(root/folder/name) != digest: raise ValueError(f'Frozen {category} changed: {name}')
    return manifest


def verify_upstream(upstream):
    # Cross-study verification intentionally does not call the upstream runner's
    # self-location guard: this module executes from a DIFFERENT frozen snapshot.
    manifest = json.loads((upstream/'freeze_manifest.json').read_text(encoding='utf-8'))
    for category, folder in (('source_sha256','source_snapshot'),('models_sha256','models')):
        for name,digest in manifest[category].items():
            if sha256(upstream/folder/name) != digest:
                raise ValueError('Upstream frozen artifact changed: ' + name)
    return manifest


def gate(upstream):
    path = upstream/'study_status.json'
    if not path.exists(): return False, 'upstream status missing'
    try: state = json.loads(path.read_text(encoding='utf-8'))
    except (json.JSONDecodeError, PermissionError): return False, 'upstream status temporarily unreadable'
    if state.get('status') != 'complete':
        return False, f"upstream {state.get('status')}, phase={state.get('phase')}"
    if state.get('pilot_completed_games') != 108 or state.get('main_completed_games') != 9720:
        raise ValueError('Upstream claims complete with wrong game counts')
    return True, 'upstream reports both phases complete; full audit required before launch'


def training_command(root, mode, seed):
    return [sys.executable,'-B','-u','-m','experiments.training.paper_vdma.train',
        '--out',str(root/'training'/f'{mode}_seed{seed}'),'--mode',mode,'--seed',str(seed),
        '--steps','1000000','--n-envs','8','--horizon','32','--hidden','64','--mix-hidden','32',
        '--gamma','0.999','--actor-lr','0.0001','--critic-lr','0.001','--entropy','0.01',
        '--target-every','400','--eval-every','100000','--eval-pairs','30','--resume']


def model_audit(root):
    hashes = {}
    for mode in ('vdma_core','recurrent_ac'):
        for seed in (11,22,33):
            run = root/'training'/f'{mode}_seed{seed}'
            state = json.loads((run/'status.json').read_text(encoding='utf-8'))
            if (state['status'] != 'complete' or state['steps'] != 1000192
                    or state['mode'] != mode or state['seed'] != seed):
                raise ValueError(f'Incomplete or mismatched training: {run.name}')
            training_config = json.loads((run/'config.json').read_text(encoding='utf-8'))
            manifest = json.loads((root/'freeze_manifest.json').read_text(encoding='utf-8'))
            if training_config['source_sha256'] != manifest['source_sha256']:
                raise ValueError(f'Training did not use frozen source: {run.name}')
            hashes[run.name+'/actor_latest.pt'] = sha256(run/'actor_latest.pt')
    audit_path = root/'trained_actor_hashes.json'
    if audit_path.exists() and json.loads(audit_path.read_text(encoding='utf-8')) != hashes:
        raise ValueError('Final trained Actor changed after freeze')
    atomic_json(audit_path,hashes)
    return hashes


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--training-workers',type=int,default=3)
    p.add_argument('--evaluation-workers',type=int,default=6)
    a=p.parse_args();root=a.root.resolve();manifest=verify(root)
    if min(a.training_workers,a.evaluation_workers)<=0:p.error('Positive worker count required')
    upstream=Path(manifest['upstream'])
    lock=root/'queue.lock'
    with lock.open('x') as f:f.write(str(os.getpid()))
    status={'status':'waiting','phase':'upstream_mc','pid':os.getpid(),'started_china':now(),
            'upstream':str(upstream),'training_runs':6,'target_steps_per_run':1000000,'evaluation_games':7128}
    children={}
    def save(**extra):
        status.update(extra);status['updated_china']=now();atomic_json(root/'study_status.json',status)
        lines=['# Paper baseline follow-on study','',f'Status: {status["status"]}',f'Phase: {status["phase"]}',
               f'Upstream: {upstream.name}',f'Training: {status.get("completed_training_runs",0)}/6',
               f'Matches: {status.get("completed_evaluation_games",0)}/7128','',
               'SGS-VDMA core adaptation, not a full reproduction. Matched recurrent-AC control.',
               'No training begins before the upstream Monte Carlo study completes and passes audit.']
        (root/'STATUS.md').write_text('\n'.join(lines)+'\n')
    try:
        while True:
            ready,reason=gate(upstream);save(reason=reason)
            if ready:break
            time.sleep(30)
        verify_upstream(upstream)
        for phase,pairs,seed in [('pilot',3,105600000),('main',270,105700000)]:
            audit_phase(upstream,phase,pairs,seed,[1024,4096,16384],128)
        atomic_json(root/'upstream_audit.json',{'verified_china':now(),'status':'complete',
            'pilot_games':108,'main_games':9720,'frozen_source_and_models':'verified'})
        verify(root)
        pending=[(mode,seed) for seed in (11,22,33) for mode in ('vdma_core','recurrent_ac')]
        complete=set()
        for mode,seed in pending:
            file=root/'training'/f'{mode}_seed{seed}'/'status.json'
            if file.exists() and json.loads(file.read_text(encoding='utf-8')).get('status')=='complete':complete.add((mode,seed))
        pending=[job for job in pending if job not in complete]
        save(status='running',phase='training',completed_training_runs=len(complete))
        last_plot=0
        while pending or children:
            while pending and len(children)<a.training_workers:
                mode,seed=pending.pop(0);logpath=root/f'{mode}_seed{seed}.log'
                log=logpath.open('a')
                child=subprocess.Popen(training_command(root,mode,seed),cwd=root/'source_snapshot',
                    stdout=log,stderr=subprocess.STDOUT,
                    creationflags=subprocess.CREATE_NO_WINDOW if os.name=='nt' else 0)
                children[(mode,seed)]=(child,log)
            for job,(child,log) in list(children.items()):
                if child.poll() is not None:
                    log.close();del children[job]
                    if child.returncode:raise RuntimeError(f'Training failed {job}; inspect its log')
                    file=root/'training'/f'{job[0]}_seed{job[1]}'/'status.json'
                    if json.loads(file.read_text(encoding='utf-8')).get('status')!='complete':raise RuntimeError('Training exited incomplete')
                    complete.add(job)
            progress={}
            for mode in ('vdma_core','recurrent_ac'):
                for seed in (11,22,33):
                    file=root/'training'/f'{mode}_seed{seed}'/'status.json'
                    if file.exists():progress[f'{mode}_seed{seed}']=json.loads(file.read_text(encoding='utf-8'))
            save(completed_training_runs=len(complete),active_training_pids=[v[0].pid for v in children.values()],training=progress)
            if time.monotonic()-last_plot>120:
                figures(root,[]);last_plot=time.monotonic()
            if pending or children:time.sleep(15)
        model_audit(root);verify(root)
        save(phase='evaluation',active_training_pids=[])
        cmd=[sys.executable,'-B','-u','-m','experiments.evaluation.paper_baselines',
            '--root',str(root),'--workers',str(a.evaluation_workers)]
        with (root/'evaluation_stdout.log').open('a') as log:
            child=subprocess.Popen(cmd,cwd=root/'source_snapshot',stdout=log,stderr=subprocess.STDOUT,
                creationflags=subprocess.CREATE_NO_WINDOW if os.name=='nt' else 0)
            save(evaluation_pid=child.pid)
            while child.poll() is None:
                path=root/'evaluation'/'summary.json'
                if path.exists():
                    state=json.loads(path.read_text(encoding='utf-8'));save(completed_evaluation_games=state['completed_games'])
                if time.monotonic()-last_plot>120:
                    rows=[json.loads(p.read_text(encoding='utf-8')) for p in (root/'evaluation'/'games').glob('*.json')]
                    figures(root,rows);last_plot=time.monotonic()
                time.sleep(15)
            if child.returncode:raise RuntimeError('Evaluation failed; inspect evaluation_stdout.log')
        rows=audit(root,make_jobs(root));model_audit(root);verify(root);figures(root,rows)
        save(status='complete',phase='complete',completed_evaluation_games=len(rows),finished_china=now(),evaluation_pid=None)
    except BaseException as exc:
        save(status='failed',error=repr(exc),active_training_pids=[v[0].pid for v in children.values()])
        # Do not kill independently checkpointing children; their PIDs are retained for recovery.
        raise
    finally:
        for child,log in children.values():log.close()
        lock.unlink(missing_ok=True)


if __name__=='__main__':main()
