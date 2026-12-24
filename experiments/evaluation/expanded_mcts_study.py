"""Frozen, dependency-queued v0.2 ISMCTS versus equal-step flat MC study.

Neither MC policy trains. Both sample posterior worlds, use random tails and the
same horizon/material cutoff. The independent variable is tree allocation plus
engine-decision budget. A separate stage compares every final MAPPO replica.
"""
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
from collections import Counter, defaultdict
from pathlib import Path
from datetime import datetime
import argparse
import hashlib
import json
import os
import random
import shutil
import time
from experiments.evaluation import expanded_baselines as base
from sgs2v2.engine import Game
from sgs2v2.agents.mcts.agent import InformationSetMCTSAgent
from sgs2v2.agents.rollout.budgeted import BudgetedFlatRolloutAgent


METHODS=('flat','ismcts')
COUNTERS=('engine_steps','simulations','terminal_simulations','truncated_simulations',
          'horizon_truncations','budget_truncations','tree_nodes','tree_edges',
          'tree_selection_steps','root_actions','visited_root_actions')


def design(budgets, opponents, model_names=(), direct=True, model_budget=1024):
    groups=[dict(id=f'{method}_b{budget}_vs_{opp}',a=method,b=opp,budget=budget,purpose='common_opponent')
            for budget in budgets for method in METHODS for opp in opponents]
    if direct:
        groups.extend(dict(id=f'ismcts_vs_flat_b{budget}',a='ismcts',b='flat',budget=budget,purpose='direct') for budget in budgets)
    groups.extend(dict(id=f'ismcts_b{model_budget}_vs_{name}',a='ismcts',b=name,budget=model_budget,purpose='mappo_final') for name in model_names)
    return groups


def policy_seed(seed, seat, name):
    # Tree and flat use exactly the same deterministic RNG family. Choices may
    # diverge, but algorithm names do not introduce an avoidable seed confound.
    family='mc' if name in METHODS else name
    return seed*1009+seat*7919+int(hashlib.sha256(family.encode()).hexdigest()[:8],16)


def make_agent(name, seed, config, budget):
    if name in METHODS:
        cls=InformationSetMCTSAgent if name=='ismcts' else BudgetedFlatRolloutAgent
        return cls(budget=budget,horizon=config['horizon'],seed=seed,evaluator='material')
    if name.startswith('mappo_'):
        import torch
        from sgs2v2.agents.mappo.agent import MAPPOAgent
        torch.set_num_threads(1)
        return MAPPOAgent(config['checkpoints'][name],deterministic=True)
    return base.make_agent(name,seed,config)


def play_game(group,seed,team_a,config):
    game=Game(seed,ruleset='v0.2');expected=Counter(game.card_counts)
    names={team_a:group['a'],1-team_a:group['b']}
    agents={seat:make_agent(names[p['team']],policy_seed(seed,seat,names[p['team']]),config,group['budget'])
            for seat,p in enumerate(game.players)}
    timing={n:dict(decisions=0,choice_decisions=0,wall_seconds=0.,cpu_seconds=0.,max_wall_seconds=0.,nodes=0,edges=0) for n in names.values()}
    simulations={n:Counter() for n in names.values()};max_depth={n:0 for n in names.values()}
    uses={n:Counter() for n in names.values()};phases=Counter();digest=hashlib.sha256();decisions=0;started=time.perf_counter()
    while not game.terminal:
        seat=game.current;name=names[game.players[seat]['team']];agent=agents[seat];obs=game.observe(seat)
        if any(p['hand'] is not None for p in obs['players'] if p['seat']!=seat):raise AssertionError('Private observation leak')
        phase=game.phase;phases[phase]+=1
        tick,cpu=time.perf_counter(),time.process_time();action=agent.choose_action(obs)
        elapsed,cpu_elapsed=time.perf_counter()-tick,time.process_time()-cpu
        stats=timing[name];stats['decisions']+=1;stats['choice_decisions']+=int(len(obs['legal_actions'])>1)
        stats['wall_seconds']+=elapsed;stats['cpu_seconds']+=cpu_elapsed;stats['max_wall_seconds']=max(stats['max_wall_seconds'],elapsed)
        if name in METHODS:
            s=agent.last_stats
            if s.engine_steps>group['budget']:raise AssertionError('Simulation budget exceeded')
            if s.terminal_simulations+s.truncated_simulations!=s.simulations:raise AssertionError('Simulation accounting mismatch')
            simulations[name].update({key:getattr(s,key) for key in COUNTERS})
            max_depth[name]=max(max_depth[name],s.maximum_tree_depth)
            stats['nodes']+=s.tree_nodes;stats['edges']+=s.tree_edges
        if action not in obs['legal_actions']:raise AssertionError('Illegal policy action')
        if action['type'].startswith('use_'):uses[name][action['type'][4:]]+=1
        digest.update(json.dumps([seat,phase,action],sort_keys=True,separators=(',',':')).encode())
        game.step(action);decisions+=1
        if game.card_conservation()!=expected:raise AssertionError('Card conservation')
        if decisions>config['decision_cap']:raise RuntimeError('Safety cap is an error, not a draw')
    result='draw' if game.winner is None else 'win' if game.winner==team_a else 'loss'
    return dict(group=group['id'],policy_a=group['a'],policy_b=group['b'],seed=seed,team_a=team_a,ruleset='v0.2',
        winner=game.winner,result=result,turns=game.turn_count,decisions=decisions,elapsed_seconds=time.perf_counter()-started,
        timing=timing,simulations={n:dict(s) for n,s in simulations.items()},maximum_tree_depth=max_depth,
        active_uses={n:dict(v) for n,v in uses.items()},phases=dict(phases),trajectory_sha256=digest.hexdigest(),conservation_checked=True)


def play_pair(job):
    group,seed,config=job
    return dict(group=group['id'],seed=seed,rows=[play_game(group,seed,t,config) for t in (0,1)])


def source_hashes():
    root=Path(__file__).resolve().parents[2]
    return {p.relative_to(root).as_posix():hashlib.sha256(p.read_bytes()).hexdigest()
            for folder in ('sgs2v2','experiments') for p in sorted((root/folder).rglob('*.py'))}


def summarize(records, config, plan, complete):
    value=base.summarize(records,config,complete,plan)
    value['target_games']=sum(g['pairs']*2 for g in plan)
    value['uncertainty_note']='Seed-block bootstrap; common opponent comparisons pair the same game seeds. Equal engine steps per choice, not equal wall time. Single-root-observer ISMCTS approximation.'
    for group in value['groups']:
        rows=[r for b in records if b['group']==group['id'] for r in b['rows']]
        group['simulations']={name:dict(sum((Counter(r['simulations'][name]) for r in rows),Counter())) for name in (group['a'],group['b'])}
    # The difference is paired within seed, rather than subtracting unrelated CIs.
    contrasts=[]
    for budget in sorted({g['budget'] for g in plan if g['purpose']=='common_opponent'}):
        for opponent in config['opponents']:
            maps=[]
            for method in METHODS:
                gid=f'{method}_b{budget}_vs_{opponent}'
                maps.append({b['seed']:sum(r['result']=='win' for r in b['rows'])/2 for b in records if b['group']==gid})
            common=sorted(maps[0].keys()&maps[1].keys())
            if common:
                diffs=[maps[1][s]-maps[0][s] for s in common]
                contrasts.append(dict(budget=budget,opponent=opponent,seed_pairs=len(common),
                    ismcts_minus_flat=sum(diffs)/len(diffs),paired_bootstrap95=base.bootstrap(diffs)))
    value['tree_vs_flat_contrasts']=contrasts
    return value


def render(out, summary,config):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    groups=summary['groups'];opponents=config['opponents']
    for cost in (False,True):
        fig,axes=plt.subplots(1,len(opponents),figsize=(5*len(opponents),3.8),squeeze=False)
        for ax,opp in zip(axes[0],opponents):
            for method,color,label in [('flat','#d27424','Flat MC'),('ismcts','#1d65a6','ISMCTS')]:
                rows=sorted([g for g in groups if g['purpose']=='common_opponent' and g['a']==method and g['b']==opp],key=lambda g:g['budget'])
                xs=[g['budget'] for g in rows]
                if cost:
                    ys=[1000*g['timing'][method]['cpu_seconds']/max(1,g['timing'][method]['decisions']) for g in rows]
                    ax.plot(xs,ys,'o-',label=label,color=color)
                else:
                    ys=[g['win_rate'] for g in rows]
                    errs=[[max(0,g['win_rate']-g['paired_bootstrap95'][0]) for g in rows],
                          [max(0,g['paired_bootstrap95'][1]-g['win_rate']) for g in rows]]
                    ax.errorbar(xs,ys,yerr=errs,marker='o',capsize=3,label=label,color=color)
            ax.set(xscale='log',xlabel='Simulated decisions / choice',ylabel='CPU ms / decision' if cost else 'Win rate',title=f'Against {opp}')
            if cost:ax.set_yscale('log')
            else:ax.set_ylim(-.02,1.02)
            ax.set_xticks(config['budgets'],[str(b) for b in config['budgets']]);ax.grid(alpha=.2);ax.legend(frameon=False)
        fig.tight_layout();name='budget_cost' if cost else 'budget_winrate'
        for suffix in ('png','pdf'):fig.savefig(out/f'{name}.{suffix}',dpi=200)
        plt.close(fig)
    rows=[g for g in groups if g['purpose']=='mappo_final']
    if rows:
        fig,ax=plt.subplots(figsize=(7,3.8));xs=list(range(len(rows)))
        ax.errorbar(xs,[g['win_rate'] for g in rows],yerr=[
            [max(0,g['win_rate']-g['paired_bootstrap95'][0]) for g in rows],
            [max(0,g['paired_bootstrap95'][1]-g['win_rate']) for g in rows]],fmt='o',capsize=4)
        ax.set(xticks=xs,xticklabels=[g['b'].replace('mappo_','').replace('centralized','Global').replace('local','Local') for g in rows],
               ylabel='ISMCTS win rate',ylim=(-.02,1.02));ax.tick_params(axis='x',rotation=25);ax.axhline(.5,color='gray',ls='--',lw=1);ax.grid(axis='y',alpha=.2)
        fig.tight_layout()
        for suffix in ('png','pdf'):fig.savefig(out/f'mappo_opponents.{suffix}',dpi=200)
        plt.close(fig)



def retain_full_checkpoints(training_root, out):
    """Retain both networks and optimizer state at roughly 100k-step intervals.

    Training writes latest.pt atomically. Copy to a staging file first, then read
    its actual step number; a concurrent training update cannot mislabel a file.
    Previously completed runs can only contribute their final full checkpoint.
    """
    import torch
    torch.set_num_threads(1)
    retained=[]
    for directory in sorted(Path(training_root).glob('*_seed*')):
        state_path=directory/'status.json';source=directory/'latest.pt'
        if not state_path.exists() or not source.exists():continue
        state=json.loads(state_path.read_text(encoding='utf-8'));reported=state.get('steps',0)
        destination=out/'checkpoint_archive'/directory.name
        saved=sorted(destination.glob('full_step_*.pt')) if destination.exists() else []
        previous=max((int(p.stem.removeprefix('full_step_')) for p in saved),default=-1)
        final=state.get('status')=='complete'
        if previous>=0 and reported//100000<=previous//100000 and not(final and reported>previous):continue
        destination.mkdir(parents=True,exist_ok=True);temp=destination/'copy.partial.pt'
        for attempt in range(4):
            try:shutil.copyfile(source,temp);break
            except PermissionError:
                if attempt==3:raise
                time.sleep(.05*(attempt+1))
        payload=torch.load(temp,map_location='cpu',weights_only=False)
        required={'actor','critic','actor_optimizer','critic_optimizer','collector','steps','python_rng','numpy_rng','torch_rng'}
        if not required.issubset(payload):raise ValueError('Incomplete training checkpoint')
        step=payload['steps'];target=destination/f'full_step_{step:09d}.pt'
        temp.replace(target)
        retained.append(dict(run=directory.name,steps=step,path=str(target)))
        del payload
    if retained:
        files=sorted((out/'checkpoint_archive').glob('*/full_step_*.pt'))
        base.atomic_json(out/'checkpoint_archive'/'manifest.json',dict(
            snapshots=[dict(run=p.parent.name,steps=int(p.stem.removeprefix('full_step_')),bytes=p.stat().st_size) for p in files],
            note='Additional full snapshots from queue registration onward, roughly every 100k decisions. Historical Actor-only archives remain in original training outputs.'))
    return retained


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,required=True);p.add_argument('--wait-for',type=Path)
    p.add_argument('--models-from',type=Path);p.add_argument('--pairs',type=int,default=100)
    p.add_argument('--model-pairs',type=int,default=50);p.add_argument('--model-budget',type=int,default=1024)
    p.add_argument('--budgets',type=int,nargs='+',default=[256,1024,4096]);p.add_argument('--horizon',type=int,default=128)
    p.add_argument('--opponents',nargs='+',choices=['fixed','probability'],default=['fixed','probability'])
    p.add_argument('--workers',type=int,default=2);p.add_argument('--seed',type=int,default=75300000)
    p.add_argument('--no-direct',action='store_true');p.add_argument('--resume',action='store_true');a=p.parse_args();a.out=a.out.resolve()
    if min(a.pairs,a.model_pairs,a.model_budget,a.horizon,a.workers,*a.budgets)<1 or len(set(a.budgets))!=len(a.budgets):p.error('Positive unique budgets required')
    names=[f'mappo_{mode}_seed{seed}' for mode in ('centralized','local') for seed in (11,22,33)] if a.models_from else []
    plan=design(a.budgets,a.opponents,names,not a.no_direct,a.model_budget)
    for g in plan:g['pairs']=a.model_pairs if g['purpose']=='mappo_final' else a.pairs
    config=dict(ruleset='v0.2',pairs=a.pairs,model_pairs=a.model_pairs,seed=a.seed,horizon=a.horizon,
                evaluator='material',budgets=a.budgets,opponents=a.opponents,decision_cap=10000,
                models_from=str(a.models_from.resolve()) if a.models_from else None,
                wait_for=str(a.wait_for.resolve()) if a.wait_for else None)
    identity=dict(config=config,groups=plan,source_sha256=source_hashes(),workers=a.workers,
        target_games=sum(g['pairs']*2 for g in plan),note='Random continuation for both flat MC and ISMCTS. No tuning, no training. All six final MAPPO replicas are tested without checkpoint selection.')
    a.out.mkdir(parents=True,exist_ok=True);manifest=a.out/'manifest.json'
    if manifest.exists():
        if not a.resume or json.loads(manifest.read_text(encoding='utf-8'))!=identity:raise ValueError('Use original frozen source/config with --resume')
    else:
        if a.resume:raise ValueError('Missing manifest')
        if any(a.out.iterdir()):raise ValueError('Use empty output directory')
        base.atomic_json(manifest,identity)
    import msvcrt
    lock=(a.out/'runner.lock').open('a+b')
    if lock.seek(0,2)==0:lock.write(b'0');lock.flush()
    lock.seek(0);msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
    records=[];started=time.perf_counter();compute_start=None
    def status(state,**extra):
        counts=Counter(b['group'] for b in records)
        value=dict(status=state,pid=os.getpid(),updated=datetime.now().astimezone().isoformat(),
            completed_games=2*len(records),target_games=identity['target_games'],elapsed_seconds=time.perf_counter()-started,
            compute_seconds=time.perf_counter()-compute_start if compute_start else 0,
            dependency=config['wait_for'],groups={g['id']:counts[g['id']]*2 for g in plan},**extra)
        base.atomic_json(a.out/'status.json',value)
        (a.out/'STATUS.md').write_text(f"# Expanded ISMCTS study\n\nStatus: {state}\nGames: {2*len(records)}/{identity['target_games']}\nDependency: {config['wait_for']}\n",encoding='utf-8')
    try:
        if a.wait_for:
            while True:
                if a.models_from:retain_full_checkpoints(a.models_from,a.out)
                if not a.wait_for.exists():status('waiting',reason='dependency status not created')
                else:
                    dependency=json.loads(a.wait_for.read_text(encoding='utf-8'));state=dependency.get('status')
                    if state=='complete':break
                    if state in ('failed','interrupted'):raise RuntimeError(f'Predecessor {state}; inspect before starting dependent matches')
                    status('waiting',dependency_state=state)
                time.sleep(30)
        if a.models_from:retain_full_checkpoints(a.models_from,a.out)
        checkpoints={};hashes={}
        for name in names:
            source=a.models_from/name.removeprefix('mappo_')/'actor_latest.pt'
            state=json.loads((source.parent/'status.json').read_text(encoding='utf-8'))
            if state['status']!='complete' or state['steps']<state['target_steps']:raise ValueError(f'Incomplete model: {name}')
            digest=hashlib.sha256(source.read_bytes()).hexdigest();destination=a.out/'models'/f'{name}.pt'
            destination.parent.mkdir(parents=True,exist_ok=True)
            if destination.exists():
                if hashlib.sha256(destination.read_bytes()).hexdigest()!=digest:raise ValueError('Model changed since study start')
            else:shutil.copyfile(source,destination)
            checkpoints[name]=str(destination);hashes[name]=digest
        models_file=a.out/'model_manifest.json';model_manifest=dict(checkpoints=checkpoints,sha256=hashes)
        if models_file.exists() and json.loads(models_file.read_text(encoding='utf-8'))!=model_manifest:raise ValueError('Model manifest changed')
        base.atomic_json(models_file,model_manifest);config=dict(config,checkpoints=checkpoints)
        jobs=[]
        # Cheap controls run first; MAPPO stage follows. Each stage interleaves settings per seed.
        for stage in ('common_opponent','direct','mappo_final'):
            subset=[g for g in plan if g['purpose']==stage]
            for i in range(max((g['pairs'] for g in subset),default=0)):
                order=[g for g in subset if i<g['pairs']];random.Random(a.seed+i).shuffle(order)
                for g in order:
                    seed=a.seed+i;path=a.out/'pairs'/g['id']/f'{seed}.json'
                    if path.exists():
                        b=json.loads(path.read_text(encoding='utf-8'));base.audit_pair(b,g,seed,config);records.append(b)
                    else:jobs.append((g,seed,config))
        compute_start=time.perf_counter();status('running');iterator=iter(jobs)
        with ProcessPoolExecutor(max_workers=a.workers) as pool:
            pending={}
            def refill():
                while len(pending)<a.workers:
                    job=next(iterator,None)
                    if job is None:break
                    pending[pool.submit(play_pair,job)]=job
            refill()
            while pending:
                done,_=wait(pending,timeout=15,return_when=FIRST_COMPLETED)
                for f in done:
                    g,seed,_=pending.pop(f);b=f.result();base.audit_pair(b,g,seed,config)
                    base.atomic_json(a.out/'pairs'/g['id']/f'{seed}.json',b);records.append(b)
                    print(f'games={2*len(records)}/{identity["target_games"]} group={g["id"]} seed={seed}',flush=True)
                refill();status('running',active=[dict(group=j[0]['id'],seed=j[1]) for j in pending.values()])
        expected={(g['id'],a.seed+i) for g in plan for i in range(g['pairs'])}
        if {(b['group'],b['seed']) for b in records}!=expected or len(records)!=len(expected):raise AssertionError('Pair coverage mismatch')
        if source_hashes()!=identity['source_sha256']:raise AssertionError('Sources changed')
        records.sort(key=lambda b:(b['group'],b['seed']))
        summary=summarize(records,config,plan,True);base.atomic_json(a.out/'summary.json',summary)
        with (a.out/'games.jsonl').open('w',encoding='utf-8') as f:
            for block in records:
                for row in block['rows']:f.write(json.dumps(row)+'\n')
        render(a.out,summary,config)
        base.atomic_json(a.out/'audit.json',dict(passed=True,games=2*len(records),complete_pairs=len(records),
            card_conservation=True,private_observation_boundary=True,simulation_budgets_checked=True,source_hashes_checked=True,model_sha256=hashes))
        status('complete')
    except BaseException as exc:status('failed',error=repr(exc));raise
    finally:
        lock.seek(0);msvcrt.locking(lock.fileno(),msvcrt.LK_UNLCK,1);lock.close()


if __name__=='__main__':main()