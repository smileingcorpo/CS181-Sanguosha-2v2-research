"""Resume a trusted frozen MAPPO checkpoint with audited I/O-only retry adapters.

Original source snapshots/config hashes are left untouched. Runtime overrides wrap
only the two atomic file writers; no policy, optimizer, RNG or evaluation changes.
"""
import argparse
import functools
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import sys
import threading
import time
from datetime import datetime,timezone,timedelta


def retry_writer(writer, attempts=12):
    @functools.wraps(writer)
    def guarded(*args,**kwargs):
        for attempt in range(attempts):
            try:
                return writer(*args,**kwargs)
            except PermissionError:
                if attempt+1==attempts:raise
                print(f'I/O sharing/permission retry {attempt+1}/{attempts}: {args[0]}',flush=True)
                time.sleep(min(.05*2**attempt,1.))
    return guarded


def preserve_log_tail(path,backup,checkpoint_steps):
    """Preserve the entire original before rolling metrics back to the checkpoint."""
    if not path.exists():return
    shutil.copy2(path,backup/path.name)
    retained=[]
    for line in path.read_text(encoding='utf-8').splitlines():
        if not line.strip():continue
        row=json.loads(line)
        if row.get('steps',0)<=checkpoint_steps:retained.append(line)
    path.write_text('\n'.join(retained)+ ('\n' if retained else ''),encoding='utf-8')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--run',required=True)
    a=p.parse_args();root=a.root.resolve();run=(root/a.run).resolve();snapshot=root/'source_snapshot'
    if not re.fullmatch(r'(centralized|local)_seed\d+',a.run) or run.parent!=root:
        p.error('Invalid run directory')
    if (root/'suite.lock').exists() or (run/'runner.lock').exists():
        p.error('Run/controller lock exists; verify no live owner before recovery')
    old_status=json.loads((run/'status.json').read_text(encoding='utf-8'))
    if old_status['status']=='complete':p.error('Completed runs must not be restarted')
    settings=json.loads((run/'config.json').read_text(encoding='utf-8'))
    for name,expected in settings['source_sha256'].items():
        if hashlib.sha256((snapshot/name).read_bytes()).hexdigest()!=expected:
            raise ValueError('Frozen source mismatch: '+name)
    # Prioritize the frozen tree even when this helper lives in the current workspace.
    sys.path.insert(0,str(snapshot))
    import torch
    import experiments.training.train_mappo as training
    import experiments.training.run_suite as suite
    if not Path(training.__file__).resolve().is_relative_to(snapshot):
        raise RuntimeError('Training imported from the wrong source tree')
    checkpoint=torch.load(run/'latest.pt',map_location='cpu',weights_only=False)
    if checkpoint['config']!=settings['config'] or checkpoint['source_sha256']!=settings['source_sha256']:
        raise ValueError('Checkpoint does not match the saved experiment')
    stamp=datetime.now(timezone(timedelta(hours=8))).strftime('%Y%m%d_%H%M%S')
    backup=run/f'recovery_{stamp}'
    backup.mkdir()
    for name in ('status.json','STATUS.md','config.json'):
        if (run/name).exists():shutil.copy2(run/name,backup/name)
    for name in ('suite_status.json','STATUS.md','suite_stderr.log'):
        if (root/name).exists():shutil.copy2(root/name,backup/('suite_'+name))
    checkpoint_steps=checkpoint['steps']
    record={'started_china':datetime.now(timezone(timedelta(hours=8))).isoformat(),
            'pid':os.getpid(),'run':a.run,'checkpoint_steps':checkpoint_steps,
            'failed_status':old_status,'checkpoint_sha256':hashlib.sha256((run/'latest.pt').read_bytes()).hexdigest(),
            'adapter_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            'algorithm_source_sha256':settings['source_sha256'],
            'patch':'Runtime PermissionError retries around atomic_json and atomic_torch only',
            'backup_directory':str(backup),'status':'recovering'}
    for name in ('metrics.jsonl','evaluations.jsonl'):
        preserve_log_tail(run/name,backup,checkpoint_steps)
    training.atomic_json=retry_writer(training.atomic_json)
    training.atomic_torch=retry_writer(training.atomic_torch)
    training.atomic_json(backup/'recovery.json',record)
    stop=threading.Event()
    names=[f'{mode}_seed{seed}' for seed in (11,22,33) for mode in ('centralized','local')]
    def update_controller(state):
        rows={name:json.loads((root/name/'status.json').read_text()) for name in names}
        training.atomic_json(root/'suite_status.json',{'status':state,'pid':os.getpid(),'runs':rows,'failures':[],
                            'recovery':str(backup/'recovery.json'),
                            'note':'Original frozen training resumed with audited file-write retries'})
        lines=['# Shared PPO critic-information experiment','',f'Status: {state}',
               'Target allied decisions per run: 1000000','',
               '| Run | Status | Decisions | Games |','|---|---|---:|---:|']
        lines += [f"| {name} | {s['status']} | {s.get('steps',0)} | {s.get('completed_training_games',0)} |" for name,s in rows.items()]
        (root/'STATUS.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
        return rows
    def monitor():
        while not stop.wait(30):
            try:
                update_controller('recovering')
                suite.render_curves(root)
            except Exception as exc:
                print('Nonfatal progress/plot update:',repr(exc),flush=True)
    thread=threading.Thread(target=monitor,daemon=True)
    update_controller('recovering');thread.start()
    argv=['train_mappo','--out',str(run),'--steps',str(old_status['target_steps']),'--resume']
    for key,value in settings['config'].items():argv.extend(('--'+key.replace('_','-'),str(value)))
    try:
        sys.argv=argv
        training.main()
        stop.set();thread.join(timeout=10)
        rows=update_controller('complete')
        if not all(s['status']=='complete' for s in rows.values()):
            update_controller('incomplete');raise RuntimeError('Another run is incomplete')
        suite.render_curves(root)
        record['status']='complete'
        record['finished_china']=datetime.now(timezone(timedelta(hours=8))).isoformat()
        training.atomic_json(backup/'recovery.json',record)
    except BaseException as exc:
        record.update(status='failed',error=repr(exc))
        training.atomic_json(backup/'recovery.json',record)
        update_controller('failed')
        raise
    finally:
        stop.set();thread.join(timeout=10)


if __name__=='__main__':main()
