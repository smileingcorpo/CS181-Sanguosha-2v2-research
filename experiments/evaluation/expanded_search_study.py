"""Checkpointed v0.2/v0.3 minimax depth study with common swapped-seat seeds."""
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
from pathlib import Path
from collections import Counter
import argparse
import hashlib
import json
import os
import random
import shutil
from dataclasses import asdict
import time
from experiments.evaluation import expanded_baselines as base
from sgs2v2.agents.search.agent import COUNT_EVALUATORS, DEFAULT_EVALUATORS, EVALUATORS, TYPE_EVALUATORS


def design(depths, evaluators, opponents):
    return [dict(id=f'{e}_d{d}_vs_{o}', a='search', b=o, purpose='depth_evaluator_control',
                 depth=d, evaluator=e) for e in evaluators for d in depths for o in opponents]


def run_pair(job):
    group, seed, config = job
    return base.play_pair((group, seed, dict(config, depth=group['depth'], evaluator=group['evaluator'])))


def source_identity():
    root, files = base.source_files()
    files[Path(__file__).relative_to(root).as_posix()] = Path(__file__)
    return {name:hashlib.sha256(p.read_bytes()).hexdigest() for name,p in files.items()}


def render(root, plan, records):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    opponents = list(dict.fromkeys(g['b'] for g in plan))
    fig, axes = plt.subplots(1, len(opponents), figsize=(5*len(opponents), 3.7), squeeze=False)
    results = {g['id']:[r for r in records if r['group']==g['id']] for g in plan}
    for ax, opponent in zip(axes[0], opponents):
        for evaluator in dict.fromkeys(g['evaluator'] for g in plan):
            xs, ys, lo, hi = [], [], [], []
            for group in plan:
                if group['b']!=opponent or group['evaluator']!=evaluator: continue
                blocks=results[group['id']]
                if not blocks: continue
                values=[sum(row['result']=='win' for row in b['rows'])/2 for b in blocks]
                rate=sum(values)/len(values)
                ci=base.bootstrap(values)
                xs.append(group['depth']);ys.append(rate);lo.append(max(0,rate-ci[0]));hi.append(max(0,ci[1]-rate))
            if xs: ax.errorbar(xs,ys,yerr=[lo,hi],marker='o',capsize=3,label=evaluator)
        ax.set(xlabel='Decision depth',ylabel='Win rate',title=f'Against {opponent}',ylim=(-.02,1.02))
        ax.set_xticks(sorted({g['depth'] for g in plan}));ax.grid(alpha=.2)
        if ax.lines: ax.legend(frameon=False)
    fig.tight_layout()
    for suffix in ('png','pdf'):
        temp=root/f'depth_winrate.tmp.{suffix}';fig.savefig(temp,dpi=200);temp.replace(root/f'depth_winrate.{suffix}')
    plt.close(fig)
    # CPU timing distinguishes algorithm cost from concurrent wall-time contention.
    fig,axes=plt.subplots(1,len(opponents),figsize=(5*len(opponents),3.7),squeeze=False)
    for ax,opponent in zip(axes[0],opponents):
        for evaluator in dict.fromkeys(g['evaluator'] for g in plan):
            xs,ys=[],[]
            for g in plan:
                if g['b']!=opponent or g['evaluator']!=evaluator:continue
                rows=[x for r in results[g['id']] for x in r['rows']]
                decisions=sum(r['timing']['search']['decisions'] for r in rows)
                if decisions:
                    xs.append(g['depth']);ys.append(1000*sum(r['timing']['search']['cpu_seconds'] for r in rows)/decisions)
            if xs:ax.plot(xs,ys,'o-',label=evaluator)
        ax.set(xlabel='Decision depth',ylabel='CPU ms / decision',title=f'Against {opponent}',yscale='log')
        ax.set_xticks(sorted({g['depth'] for g in plan}));ax.grid(alpha=.2)
        if ax.lines:ax.legend(frameon=False)
    fig.tight_layout()
    for suffix in ('png','pdf'):
        temp=root/f'depth_cost.tmp.{suffix}';fig.savefig(temp,dpi=200);temp.replace(root/f'depth_cost.{suffix}')
    plt.close(fig)


def depth_differences(records, plan):
    """Paired win-rate differences from the shallowest depth, not independent CIs."""
    output = []
    for evaluator in dict.fromkeys(g['evaluator'] for g in plan):
        for opponent in dict.fromkeys(g['b'] for g in plan):
            settings = sorted((g for g in plan if g['evaluator'] == evaluator and g['b'] == opponent),
                              key=lambda g: g['depth'])
            if not settings:
                continue
            reference = settings[0]
            def blocks(group):
                return {r['seed']: sum(row['result'] == 'win' for row in r['rows']) / 2
                        for r in records if r['group'] == group['id']}
            ref = blocks(reference)
            for group in settings[1:]:
                current = blocks(group)
                seeds = sorted(set(ref) & set(current))
                if not seeds:
                    continue
                delta = [current[seed] - ref[seed] for seed in seeds]
                output.append(dict(evaluator=evaluator, opponent=opponent,
                    reference_depth=reference['depth'], depth=group['depth'], seed_pairs=len(seeds),
                    mean_win_rate_difference=sum(delta)/len(delta),
                    paired_bootstrap95=base.bootstrap(delta)))
    return output


def hand_resource_differences(records, plan):
    """Compare legacy type vs count at the same depth and opponent by seed pair."""
    games = {}
    for record in records:
        games.setdefault(record['group'], {})[record['seed']] = {
            row['team_a']: row['result'] for row in record['rows']}
    by_setting = {(g['evaluator'], g['depth'], g['b']): g['id'] for g in plan}
    results = []
    for (count_evaluator, depth, opponent), count_group in by_setting.items():
        if count_evaluator == 'hp_only' or count_evaluator in TYPE_EVALUATORS:
            continue
        canonical = COUNT_EVALUATORS.get(count_evaluator, count_evaluator)
        type_evaluator = next((alias for alias, base_name in TYPE_EVALUATORS.items()
                               if base_name == canonical), None)
        type_group = by_setting.get((type_evaluator, depth, opponent))
        if type_group is None:
            continue
        ref, candidate = games.get(type_group, {}), games.get(count_group, {})
        seeds = sorted(set(ref) & set(candidate))
        if not seeds:
            continue
        deltas = [sum(int(candidate[s][team] == 'win') - int(ref[s][team] == 'win')
                      for team in (0, 1)) / 2 for s in seeds]
        results.append(dict(type_evaluator=type_evaluator, count_evaluator=count_evaluator,
            depth=depth, opponent=opponent, seed_pairs=len(seeds),
            mean_win_rate_difference=sum(deltas)/len(deltas),
            paired_bootstrap95=base.bootstrap(deltas),
            games_gained_wins=sum(ref[s][t] != 'win' and candidate[s][t] == 'win' for s in seeds for t in (0, 1)),
            games_lost_wins=sum(ref[s][t] == 'win' and candidate[s][t] != 'win' for s in seeds for t in (0, 1))))
    return results


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,required=True);p.add_argument('--pairs',type=int,default=100)
    p.add_argument('--ruleset',choices=['v0.2','v0.3'],default='v0.2')
    p.add_argument('--seed',type=int,default=74200000);p.add_argument('--depths',type=int,nargs='+',default=[1,2,3,4])
    p.add_argument('--evaluators',nargs='+',choices=EVALUATORS,default=list(DEFAULT_EVALUATORS))
    p.add_argument('--opponents',nargs='+',choices=['fixed','probability'],default=['fixed','probability'])
    p.add_argument('--samples',type=int,default=2);p.add_argument('--workers',type=int,default=2)
    p.add_argument('--resume',action='store_true');a=p.parse_args();a.out=a.out.resolve()
    if min(a.pairs,a.samples,a.workers,*a.depths)<1:p.error('Positive budgets required')
    plan=design(a.depths,a.evaluators,a.opponents)
    if len({g['id'] for g in plan})!=len(plan):p.error('Duplicate settings')
    config=dict(ruleset=a.ruleset,pairs=a.pairs,seed=a.seed,samples=a.samples,decision_cap=10000)
    identity=dict(config=config,groups=plan,source_sha256=source_identity(),
                  scoring_parameters=asdict(base.AgentParams()), profiles=base.PROFILES,
                  note='Depth counts actual decisions, not full turns. Full-width sampled-world minimax; no learning. Common seeds and swapped teams. Not time matched.')
    manifest=a.out/'manifest.json'
    if manifest.exists():
        if not a.resume or json.loads(manifest.read_text(encoding='utf-8'))!=identity:raise ValueError('Resume requires identical config and sources')
    else:
        if a.resume:raise ValueError('Missing manifest')
        a.out.mkdir(parents=True,exist_ok=True)
        if any(a.out.iterdir()):raise ValueError('Use an empty output directory')
        root, files = base.source_files()
        files[Path(__file__).relative_to(root).as_posix()] = Path(__file__)
        for name, source in files.items():
            destination=a.out/'source_snapshot'/name
            destination.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(source,destination)
        base.atomic_json(manifest,identity)
    import msvcrt
    lock=(a.out/'runner.lock').open('a+b')
    if lock.seek(0,2)==0:lock.write(b'0');lock.flush()
    lock.seek(0);msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
    records=[];jobs=[];started=time.perf_counter();target=len(plan)*a.pairs*2
    def checkpoint(state,error=None,active=None):
        counts=Counter(r['group'] for r in records)
        base.atomic_json(a.out/'status.json',dict(status=state,pid=os.getpid(),completed_games=2*len(records),target_games=target,
            elapsed_seconds=time.perf_counter()-started,groups={g['id']:counts[g['id']]*2 for g in plan},
            active=active or [],error=error))
    last_summary = 0.0
    def save_summary(complete=False):
        nonlocal last_summary
        base.atomic_json(a.out/'summary.json',base.summarize(records,config,complete,plan))
        base.atomic_json(a.out/'depth_differences.json',depth_differences(records,plan))
        base.atomic_json(a.out/'hand_resource_differences.json',hand_resource_differences(records,plan))
        if records:
            render(a.out,plan,records)
        last_summary=time.perf_counter()
    try:
        # Match all configurations on the same seed blocks; pilot uses a disjoint range.
        for offset in range(a.pairs):
            order=list(plan);random.Random(a.seed+offset).shuffle(order)
            for group in order:
                seed=a.seed+offset;path=a.out/'pairs'/group['id']/f'{seed}.json'
                if path.exists():
                    value=json.loads(path.read_text(encoding='utf-8'));base.audit_pair(value,group,seed,config);records.append(value)
                else:jobs.append((group,seed,config))
        checkpoint('running');save_summary();iterator=iter(jobs)
        with ProcessPoolExecutor(max_workers=a.workers) as pool:
            pending={}
            def refill():
                while len(pending)<a.workers:
                    job=next(iterator,None)
                    if job is None:break
                    pending[pool.submit(run_pair,job)]=job
            refill()
            while pending:
                done,_=wait(pending,timeout=15,return_when=FIRST_COMPLETED)
                for future in done:
                    group,seed,_=pending.pop(future);value=future.result();base.audit_pair(value,group,seed,config)
                    base.atomic_json(a.out/'pairs'/group['id']/f'{seed}.json',value);records.append(value)
                    print(f'games={2*len(records)}/{target} group={group["id"]} seed={seed}',flush=True)
                refill();checkpoint('running',active=[dict(group=j[0]['id'],seed=j[1]) for j in pending.values()])
                if done and time.perf_counter()-last_summary >= 120:
                    save_summary()
        expected={(g['id'],a.seed+i) for g in plan for i in range(a.pairs)}
        if {(r['group'],r['seed']) for r in records}!=expected or len(records)!=len(expected):raise AssertionError('Pair coverage mismatch')
        if source_identity()!=identity['source_sha256']:raise AssertionError('Sources changed during run')
        records.sort(key=lambda r:(r['group'],r['seed']))
        with (a.out/'games.jsonl').open('w',encoding='utf-8') as f:
            for record in records:
                for row in record['rows']:f.write(json.dumps(row)+'\n')
        save_summary(complete=True)
        base.atomic_json(a.out/'audit.json',dict(passed=True,pairs=len(records),games=2*len(records),
            card_conservation=True,private_observation_boundary=True,sources_unchanged=True))
        checkpoint('complete')
    except BaseException as exc:
        checkpoint('failed',repr(exc));raise
    finally:
        lock.seek(0);msvcrt.locking(lock.fileno(),msvcrt.LK_UNLCK,1);lock.close()


if __name__=='__main__':main()