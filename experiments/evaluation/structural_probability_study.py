"""Short independent screen/validation/test of structural probability policies."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
import hashlib
from itertools import product
import json
import os
from pathlib import Path
import random
import time

from experiments.evaluation.expanded_baselines import atomic_json,source_files
from experiments.evaluation.probability_fixed_diagnosis import observation,check_game,outcome
from experiments.tuning.screen_tactical_fixed import summarize,render
from sgs2v2.engine import Game
from sgs2v2.agents.baselines.fixed import FixedRuleAgent
from sgs2v2.agents.probability.structured_fixed import StructuralParams,StructuredProbabilityFixedAgent
from sgs2v2.agents.probability.tactical_tuned_fixed import TacticalTunedFixedAgent,TacticalScoreParams
from sgs2v2.agents.probability.tuned_fixed import DelayedScoreParams


def make_agent(params,seed,samples):
    if params is None:return FixedRuleAgent()
    if params.get('policy')=='anchor':return TacticalTunedFixedAgent(DelayedScoreParams(2.45,2.4,1.25,True),samples=samples,seed=seed)
    if params.get('policy')=='combined':return TacticalTunedFixedAgent(DelayedScoreParams(2.45,2.4,1.25,True),TacticalScoreParams(kill_damage=2.5,aoe_cost=.8),samples,seed)
    return StructuredProbabilityFixedAgent(StructuralParams(**params['structural']),samples,seed)


def plan():
    groups=[dict(id='anchor',params=dict(policy='anchor'),opponent=None),
            dict(id='combined',params=dict(policy='combined'),opponent=None)]
    for corrected,opened,overflow in product((False,True),repeat=3):
        if not corrected and not opened and not overflow:continue
        config=asdict(StructuralParams(corrected,opened,False,overflow))
        groups.append(dict(id=f'structure_{int(corrected)}{int(opened)}{int(overflow)}',params=dict(structural=config),opponent=None))
    for overflow in (False,True):
        config=asdict(StructuralParams(True,True,True,overflow))
        groups.append(dict(id=f'joint_{int(overflow)}',params=dict(structural=config),opponent=None))
    return groups


def run_pair(job):
    g,seed,samples=job;rows=[]
    for team in (0,1):
        env=Game(seed,ruleset='v0.3');agents={p['seat']:make_agent(g['params'] if p['team']==team else g['opponent'],seed*1009+p['seat']*7919,samples) for p in env.players}
        counts={};seconds=0.
        for step in range(10000):
            if env.terminal:break
            obs=observation(env);start=time.perf_counter();action=agents[env.current].choose_action(obs)
            if action not in obs['legal_actions']:raise AssertionError('Illegal action')
            if env.players[env.current]['team']==team:
                seconds+=time.perf_counter()-start;counts[action['type']]=counts.get(action['type'],0)+1
            env.step(action)
        if not env.terminal:raise RuntimeError('Safety cap exceeded')
        check_game(env)
        rows.append(dict(seed=seed,candidate_team=team,score=outcome(env,team),turns=env.turn_count,
                         seconds=seconds,counts=dict(decisions=sum(counts.values())),uses=counts,rejected={},overrides={}))
    return dict(group=g['id'],seed=seed,rows=rows)


def complexity(g):
    if g['id']=='anchor':return 0
    if g['id']=='combined':return 1
    return 2+sum(g['params'].get('structural',{}).values())


def ranked(report,groups):
    rates={g['id']:g['win_rate'] for g in report['groups']}
    return sorted(groups,key=lambda g:(-rates[g['id']],complexity(g),g['id']))


def run_stage(out,name,groups,seed,pairs,samples,workers):
    folder=out/name;declaration=dict(groups=groups,start_seed=seed,pairs=pairs,samples=samples)
    design=folder/'design.json'
    if design.exists() and json.loads(design.read_text())!=declaration:raise ValueError('Stage design changed')
    atomic_json(design,declaration)
    records=[];jobs=[]
    for i in range(pairs):
        order=list(groups);random.Random(seed+i).shuffle(order)
        for g in order:
            path=folder/'pairs'/g['id']/f'{seed+i}.json'
            if path.exists():
                r=json.loads(path.read_text())
                if r['group']!=g['id'] or r['seed']!=seed+i or [x['candidate_team'] for x in r['rows']]!=[0,1]:raise ValueError('Pair identity mismatch')
                records.append(r)
            else:jobs.append((g,seed+i,samples))
    total=len(groups)*pairs*2;start=time.perf_counter();last=start
    atomic_json(out/'status.json',dict(status='running',stage=name,pid=os.getpid(),games=len(records)*2,target_games=total))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        # map preserves submission order; bounded queue size is small in this short study.
        for r in pool.map(run_pair,jobs,chunksize=1):
            atomic_json(folder/'pairs'/r['group']/f"{r['seed']}.json",r);records.append(r)
            if time.perf_counter()-last>10:
                atomic_json(out/'status.json',dict(status='running',stage=name,pid=os.getpid(),games=len(records)*2,target_games=total))
                print(f'{name} games={len(records)*2}/{total}',flush=True);last=time.perf_counter()
    if len(records)*2!=total:raise AssertionError('Coverage mismatch')
    report=summarize(records,groups,True);atomic_json(folder/'summary.json',report);render(folder,report)
    return report


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--samples',type=int,default=32);p.add_argument('--screen-pairs',type=int,default=50)
    p.add_argument('--validation-pairs',type=int,default=100);p.add_argument('--test-pairs',type=int,default=200)
    p.add_argument('--workers',type=int,default=4);p.add_argument('--seed-offset',type=int,default=0)
    a=p.parse_args()
    if min(a.samples,a.screen_pairs,a.validation_pairs,a.test_pairs,a.workers)<1 or max(a.screen_pairs,a.validation_pairs,a.test_pairs)>=100000 or a.seed_offset<0:p.error('Invalid budgets')
    out=a.out.resolve();root,files=source_files();files[Path(__file__).relative_to(root).as_posix()]=Path(__file__)
    from experiments.tuning.screen_tactical_fixed import sources
    files.update(sources()[1])
    hashes={n:hashlib.sha256(f.read_bytes()).hexdigest() for n,f in files.items()}
    identity=dict(config={k:v for k,v in vars(a).items() if k not in ('out','workers')},sources=hashes,groups=plan())
    out.mkdir(parents=True,exist_ok=True);manifest=out/'manifest.json'
    if manifest.exists() and json.loads(manifest.read_text())!=identity:raise ValueError('Source/config mismatch')
    atomic_json(manifest,identity)
    import msvcrt
    lock=(out/'runner.lock').open('a+b')
    if lock.seek(0,2)==0:lock.write(b'0');lock.flush()
    lock.seek(0);msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
    started=time.perf_counter()
    try:
        groups=plan();offset=a.seed_offset
        screen=run_stage(out,'screen',groups,102000000+offset,a.screen_pairs,a.samples,a.workers)
        best=[g for g in ranked(screen,groups) if g['id'] not in ('anchor','combined')][:3]
        validation=groups[:2]+best
        val=run_stage(out,'validation',validation,102100000+offset,a.validation_pairs,a.samples,a.workers)
        order=ranked(val,validation);selected=order[0]
        best_structured=next(g for g in order if 'structural' in g['params'])
        frozen=dict(selected=selected,best_structured=best_structured,source='independent validation only')
        path=out/'frozen_selection.json'
        if path.exists() and json.loads(path.read_text())!=frozen:raise ValueError('Frozen selection changed')
        atomic_json(path,frozen)
        test=groups[:2]+[best_structured,dict(id='structured_vs_anchor',params=best_structured['params'],opponent=groups[0]['params'])]
        report=run_stage(out,'blind_test',test,102200000+offset,a.test_pairs,a.samples,a.workers)
        if any(hashlib.sha256(f.read_bytes()).hexdigest()!=hashes[n] for n,f in files.items()):raise ValueError('Sources changed')
        atomic_json(out/'summary.json',report)
        atomic_json(out/'selected_agent.json',dict(params=selected['params'],samples=a.samples,selection='validation only'))
        atomic_json(out/'audit.json',dict(passed=True,sources_unchanged=True,card_conservation=True,observation_only=True,selection_frozen_before_test=True))
        atomic_json(out/'status.json',dict(status='complete',elapsed_seconds=time.perf_counter()-started,
            total_games=len(groups)*a.screen_pairs*2+len(validation)*a.validation_pairs*2+len(test)*a.test_pairs*2))
    except BaseException as exc:
        atomic_json(out/'status.json',dict(status='failed',error=repr(exc)));raise
    finally:
        lock.seek(0);msvcrt.locking(lock.fileno(),msvcrt.LK_UNLCK,1);lock.close()


if __name__=='__main__':main()
