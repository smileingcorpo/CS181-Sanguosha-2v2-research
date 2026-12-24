"""Resumable paired benchmark for the v0.3 joint-physical probability agent."""
from concurrent.futures import ProcessPoolExecutor, as_completed
from collections import Counter
from pathlib import Path
import argparse
import hashlib
import json
import os
import shutil
import time

from experiments.evaluation.expanded_baselines import (
    PROFILES, audit_pair, atomic_json, play_pair, source_files, summarize,
)

POLICY_GROUPS = [
    {'id':'joint_aoe_vs_physical_probability','a':'physical_probability_joint','b':'physical_probability','purpose':'paired_ablation'},
    {'id':'joint_aoe_vs_fixed','a':'physical_probability_joint','b':'fixed','purpose':'main'},
]


def study_sources():
    root, files = source_files()
    runner = Path(__file__).resolve()
    files[str(runner.relative_to(root)).replace('\\','/')] = runner
    return root, files


def prepare(out, config, resume=False):
    out=Path(out);manifest=out/'manifest.json';root,files=study_sources()
    hashes={name:hashlib.sha256(path.read_bytes()).hexdigest() for name,path in files.items()}
    identity={'config':config,'groups':POLICY_GROUPS,'profiles':PROFILES,'source_sha256':hashes,
              'interpretation':'Exploratory fixed-budget paired comparison; no hyperparameter tuning.'}
    if manifest.exists():
        if not resume:raise ValueError('Output already initialized; pass --resume')
        if json.loads(manifest.read_text(encoding='utf-8'))!=identity:raise ValueError('Resume config/source mismatch')
    else:
        if resume:raise ValueError('Missing manifest')
        out.mkdir(parents=True,exist_ok=True)
        if any(out.iterdir()):raise ValueError('Choose an empty output directory')
        for name,path in files.items():
            dest=out/'source_snapshot'/name;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(path,dest)
        atomic_json(manifest,identity)
    return identity


def aggregate_belief_quality(records):
    combined={}
    group_by_id={group['id']:group for group in POLICY_GROUPS}
    for record in records:
        group=group_by_id[record['group']]
        if group['a']!='physical_probability' and group['b']!='physical_probability':continue
        for row in record['rows']:
            for category,value in row['belief_quality'].items():
                slot=combined.setdefault(category,{'sum_squared_error':0.0,'n':0})
                slot['sum_squared_error']+=value['sum_squared_error'];slot['n']+=value['n']
    return {name:{**value,'brier':value['sum_squared_error']/value['n'] if value['n'] else None}
            for name,value in combined.items()}


def run(out, config, workers=2, resume=False):
    identity=prepare(out,config,resume)
    out=Path(out);records=[];jobs=[];start=time.perf_counter()
    for group in POLICY_GROUPS:
        for offset in range(config['pairs']):
            seed=config['seed']+offset
            path=out/'pairs'/group['id']/f'{seed}.json'
            if path.exists():
                record=json.loads(path.read_text(encoding='utf-8'));audit_pair(record,group,seed,config);records.append(record)
            else:
                jobs.append((group,seed,config))
    def checkpoint(status):
        atomic_json(out/'summary.json',summarize(records,config,status=='complete',POLICY_GROUPS))
        atomic_json(out/'status.json',{'status':status,'completed_games':2*len(records),
                    'target_games':len(POLICY_GROUPS)*config['pairs']*2,'workers':workers,
                    'elapsed_session_seconds':time.perf_counter()-start})
    checkpoint('running')
    try:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            futures={pool.submit(play_pair,job):job for job in jobs}
            for future in as_completed(futures):
                group,seed,_=futures[future];record=future.result();audit_pair(record,group,seed,config)
                atomic_json(out/'pairs'/group['id']/f'{seed}.json',record);records.append(record)
                if len(records)%5==0 or len(records)==len(POLICY_GROUPS)*config['pairs']:
                    checkpoint('running')
        expected={(g['id'],config['seed']+i) for g in POLICY_GROUPS for i in range(config['pairs'])}
        if {(r['group'],r['seed']) for r in records}!=expected or len(records)!=len(expected):
            raise ValueError('Incomplete or duplicate paired seed set')
        # Recheck the frozen implementation before emitting a complete report.
        prepare(out,config,True)
        rows=[row for record in records for row in record['rows']]
        with (out/'games.jsonl').open('w',encoding='utf-8') as stream:
            for row in sorted(rows,key=lambda x:(x['group'],x['seed'],x['team_a'])):
                stream.write(json.dumps(row,sort_keys=True)+'\n')
        checkpoint('complete')
        atomic_json(out/'belief_quality.json',aggregate_belief_quality(records))
        atomic_json(out/'audit.json',{'passed':True,'complete_seed_pairs':len(records),
            'complete_games':len(rows),'all_card_conservation_checked':all(r['conservation_checked'] for r in rows),
            'physical_identities_checked':all(r['physical_identity_checked'] for r in rows),
            'hidden_information_boundary_checked':True,'frozen_sources_rechecked':True})
    except BaseException as exc:
        atomic_json(out/'status.json',{'status':'failed','completed_games':2*len(records),'error':repr(exc)})
        raise
    return json.loads((out/'summary.json').read_text(encoding='utf-8'))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,required=True);parser.add_argument('--pairs',type=int,default=50)
    parser.add_argument('--seed',type=int,default=84202600);parser.add_argument('--physical-samples',type=int,default=64)
    parser.add_argument('--workers',type=int,default=2);parser.add_argument('--resume',action='store_true')
    args=parser.parse_args()
    if min(args.pairs,args.physical_samples,args.workers)<=0:parser.error('budgets must be positive')
    config={'ruleset':'v0.3','pairs':args.pairs,'seed':args.seed,'depth':1,'samples':1,
            'physical_samples':args.physical_samples,'decision_cap':10000}
    print(json.dumps(run(args.out,config,args.workers,args.resume),indent=2))


if __name__=='__main__':main()
