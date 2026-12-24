"""Resumable v0.2/v0.3 round robin and matched probability-information controls.

Each atomic checkpoint is a complete pair of games with opposite team assignment.
Every seat receives only its own observation, and has a separate policy instance.
"""
from concurrent.futures import ProcessPoolExecutor, as_completed
from collections import Counter, defaultdict
from dataclasses import asdict
from itertools import combinations
from pathlib import Path
import argparse
import hashlib
import json
import math
import os
import random
import shutil
import time

from sgs2v2.engine import Game, card_kind_counts
from sgs2v2.agents.baselines import FixedRuleAgent, RandomAgent
from sgs2v2.agents.probability.agent import AgentParams, HeuristicAgent
from sgs2v2.agents.search.agent import BeliefSearchAgent

MAIN_POLICIES = ("random", "fixed", "probability", "search")
POLICY_SEEDS = {"random": 11, "fixed": 23, "prior": 37, "probability": 41, "search": 59,
                "physical_probability": 67, "physical_probability_joint": 71}
PROFILES = {
    "random": {"method":"uniform legal actions", "trained":False},
    "fixed": {"method":"fixed priorities, own cards and public HP", "inference":False,"search":False,"trained":False},
    "prior": {"method":"fixed scorer", "information":"deck composition and public hand sizes", "trained":False},
    "probability": {"method":"same fixed scorer", "information":"visible depletion and guaranteed known historical cards", "trained":False},
    "search": {"method":"posterior determinizations and full-width team minimax", "trained":False},
    "physical_probability": {"method":"joint physical-card posterior; exact-sample rescue and Duel combinations; suit/rank judgment odds", "trained":False},
    "physical_probability_joint": {"method":"physical_probability plus sample-wise joint AOE response and rescue scoring", "trained":False},
}


def atomic_json(path, value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_name(path.name+'.tmp')
    with temporary.open('w',encoding='utf-8') as f:
        json.dump(value,f,ensure_ascii=True,indent=2);f.flush();os.fsync(f.fileno())
    for attempt in range(6):
        try:os.replace(temporary,path);return
        except PermissionError:
            if attempt==5:raise
            time.sleep(.05*(attempt+1))


def make_agent(name, seed, config):
    if name=='random':return RandomAgent(seed)
    if name=='fixed':return FixedRuleAgent()
    if name in ('prior','probability'):
        return HeuristicAgent(inference_mode='deck_prior' if name=='prior' else 'history_plus_state')
    if name=='search':
        return BeliefSearchAgent(depth=config['depth'],samples=config['samples'],seed=seed,evaluator=config.get('evaluator','material'))
    if name in ('physical_probability','physical_probability_joint'):
        from sgs2v2.agents.probability.physical_agent import PhysicalProbabilityAgent
        return PhysicalProbabilityAgent(samples=config.get('physical_samples',128),seed=seed,
                                        joint_aoe=name=='physical_probability_joint')
    raise ValueError(f'Unknown policy {name}')


def groups():
    main=[{'id':f'main_{a}_{b}','a':a,'b':b,'purpose':'main'} for a,b in combinations(MAIN_POLICIES,2)]
    return main+[{'id':'control_prior_probability','a':'prior','b':'probability','purpose':'information_control'},
                 {'id':'control_prior_fixed','a':'prior','b':'fixed','purpose':'scorer_reference'}]


def source_files():
    root=Path(__file__).resolve().parents[2]
    files=[*root.joinpath('sgs2v2').rglob('*.py'),Path(__file__)]
    return root,{str(p.relative_to(root)).replace('\\','/'):p for p in sorted(files)}


def prepare(out, config, resume=False):
    out=Path(out);manifest=out/'manifest.json'
    root,files=source_files()
    hashes={name:hashlib.sha256(p.read_bytes()).hexdigest() for name,p in files.items()}
    identity={'config':config,'groups':groups(),'profiles':PROFILES,'scoring_parameters':asdict(AgentParams()),'source_sha256':hashes}
    if manifest.exists():
        if not resume:raise ValueError('Output already initialized; pass --resume')
        if json.loads(manifest.read_text(encoding='utf-8'))!=identity:raise ValueError('Resume config/source mismatch')
    else:
        if resume:raise ValueError('Missing manifest')
        out.mkdir(parents=True,exist_ok=True)
        if any(out.iterdir()):raise ValueError('Choose an empty output directory')
        for name,p in files.items():
            dest=out/'source_snapshot'/name;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(p,dest)
        atomic_json(manifest,identity)
    return identity


def play_game(group, seed, team_a, config):
    g=Game(seed,ruleset=config['ruleset'])
    names={team_a:group['a'],1-team_a:group['b']}
    agents={seat:make_agent(names[p['team']],seed*1009+seat*7919+POLICY_SEEDS[names[p['team']]],config)
            for seat,p in enumerate(g.players)}
    timing={name:{'decisions':0,'choice_decisions':0,'wall_seconds':0.,'cpu_seconds':0.,'max_wall_seconds':0.,'nodes':0,'edges':0} for name in names.values()}
    uses={name:Counter() for name in names.values()};phases=Counter();digest=hashlib.sha256()
    belief_quality={key:{'sum_squared_error':0.0,'n':0} for key in ('card_presence_sampled','card_presence_analytic','rescue_joint','duel_outcome','judgment_suit','lightning_hit')}
    expected=Counter(g.card_counts);decisions=0;started=time.perf_counter()
    while not g.terminal:
        seat=g.current;name=names[g.players[seat]['team']];agent=agents[seat]
        obs=g.observe(seat)
        if any(p['hand'] is not None for p in obs['players'] if p['seat']!=seat):raise AssertionError('Private observation leak')
        phase=g.phase;phases[phase]+=1
        tick,cpu=time.perf_counter(),time.process_time();action=agent.choose_action(obs)
        cpu_elapsed=time.process_time()-cpu;elapsed=time.perf_counter()-tick
        stats=timing[name];stats['decisions']+=1;stats['choice_decisions']+=int(len(obs['legal_actions'])>1)
        stats['wall_seconds']+=elapsed;stats['cpu_seconds']+=cpu_elapsed;stats['max_wall_seconds']=max(stats['max_wall_seconds'],elapsed)
        if name=='search':stats['nodes']+=agent.last_stats.nodes;stats['edges']+=agent.last_stats.edges
        if action not in obs['legal_actions']:raise AssertionError('Illegal policy action')
        if name=='physical_probability':
            belief=agent.last_beliefs
            def add_brier(category, probability, outcome):
                slot=belief_quality[category];slot['sum_squared_error']+=(float(probability)-float(outcome))**2;slot['n']+=1
            # Ground-truth state is read only by the evaluator after the policy
            # has chosen; it is never provided to the agent.
            for other in g.players:
                if not other['alive'] or other['seat']==seat:continue
                actual=card_kind_counts(other['hand'])
                for card in g.card_counts:
                    truth=actual[card]>0
                    add_brier('card_presence_sampled',belief.card_presence.get(other['seat'],{}).get(card,0.0),truth)
                    add_brier('card_presence_analytic',agent.last_card_beliefs.get(other['seat'],{}).get(card,0.0),truth)
            for target in g.players:
                if target['alive'] and target['hp']<=1:
                    actual_rescue=any(p['alive'] and p['team']==target['team'] and card_kind_counts(p['hand'])['peach']>0 for p in g.players)
                    add_brier('rescue_joint',belief.team_rescue.get(target['seat'],0.0),actual_rescue)
            for candidate in obs['legal_actions']:
                if candidate['type']!='use_duel':continue
                target=candidate['target'];left=card_kind_counts(g.players[target]['hand'])['kill'];right=card_kind_counts(g.players[seat]['hand'])['kill'];responder='target'
                while True:
                    available=left if responder=='target' else right
                    if available<=0:
                        source_wins=(responder=='target');break
                    if responder=='target':left-=1;responder='source'
                    else:right-=1;responder='target'
                add_brier('duel_outcome',belief.duel_source_win.get(target,0.0),source_wins)
            if g.deck:
                actual_top=g.deck[-1]
                for suit in ('spade','heart','club','diamond'):
                    add_brier('judgment_suit',belief.judgment_top.get(f'suit:{suit}',0.0),actual_top.suit==suit)
                add_brier('lightning_hit',belief.judgment_top.get('lightning_hit',0.0),actual_top.suit=='spade' and 2<=actual_top.rank<=9)
        if action['type'].startswith('use_'):uses[name][action['type'][4:]]+=1
        digest.update(json.dumps([seat,phase,action],sort_keys=True,separators=(',',':')).encode())
        g.step(action);decisions+=1
        if g.card_conservation()!=expected:raise AssertionError('Card conservation failed')
        if decisions>config['decision_cap']:raise RuntimeError('Decision safety cap; do not convert to a draw')
    events=Counter(e['kind'] for e in g.log)
    judgments=defaultdict(Counter)
    for event in g.log:
        if event['kind']=='judgment':
            outcome='hit' if event.get('hit') else 'passed' if event.get('passed') else 'failed'
            judgments[event['delayed_card']][outcome]+=1
    result='draw' if g.winner is None else 'win' if g.winner==team_a else 'loss'
    return {'group':group['id'],'policy_a':group['a'],'policy_b':group['b'],'seed':seed,'team_a':team_a,
            'ruleset':g.ruleset,'winner':g.winner,'result':result,'turns':g.turn_count,'decisions':decisions,
            'elapsed_seconds':time.perf_counter()-started,'timing':timing,'active_uses':{k:dict(v) for k,v in uses.items()},
            'phases':dict(phases),'event_counts':dict(events),'judgment_outcomes':{k:dict(v) for k,v in judgments.items()},
            'physical_identity_checked':g.ruleset=='v0.3',
            'belief_quality':{name:{**value,'brier':value['sum_squared_error']/value['n'] if value['n'] else None} for name,value in belief_quality.items()},
            'trajectory_sha256':digest.hexdigest(),'conservation_checked':True}


def play_pair(job):
    group,seed,config=job
    return {'group':group['id'],'seed':seed,'rows':[play_game(group,seed,t,config) for t in (0,1)]}


def audit_pair(record, group, seed, config):
    if record.get('group')!=group['id'] or record.get('seed')!=seed:raise ValueError('Pair identity mismatch')
    rows=record.get('rows',[])
    if len(rows)!=2 or {r.get('team_a') for r in rows}!={0,1}:raise ValueError('Missing/duplicate swapped team')
    for r in rows:
        if any(r.get(k)!=v for k,v in {'group':group['id'],'seed':seed,'policy_a':group['a'],'policy_b':group['b'],'ruleset':config['ruleset']}.items()):raise ValueError('Row identity mismatch')
        expected='draw' if r['winner'] is None else 'win' if r['winner']==r['team_a'] else 'loss'
        if r['result']!=expected or not r.get('conservation_checked'):raise ValueError('Result/conservation mismatch')
        if config['ruleset']=='v0.3' and not r.get('physical_identity_checked'):raise ValueError('Missing physical identity validation')
        if r['decisions']<=0 or r['turns']>200 or len(r['trajectory_sha256'])!=64:raise ValueError('Invalid completed game')
        for stats in r['timing'].values():
            if any(not math.isfinite(stats[k]) or stats[k]<0 for k in ('wall_seconds','cpu_seconds','max_wall_seconds')):raise ValueError('Invalid timing')
    return rows


def bootstrap(values, seed=20261215):
    if not values:return None
    rng=random.Random(seed);n=len(values)
    samples=sorted(sum(rng.choice(values) for _ in range(n))/n for _ in range(3000))
    return [samples[75],samples[2924]]


def summarize(records, config, complete=False, group_plan=None):
    records = sorted(records, key=lambda r: (r["group"], r["seed"]))
    summaries=[]
    plan=groups() if group_plan is None else group_plan
    for group in plan:
        blocks=[r for r in records if r['group']==group['id']]
        rows=[x for r in blocks for x in r['rows']]
        if not rows:continue
        n=len(rows);counts=Counter(r['result'] for r in rows)
        win_blocks=[sum(x['result']=='win' for x in r['rows'])/2 for r in blocks]
        score_blocks=[sum(1. if x['result']=='win' else .5 if x['result']=='draw' else 0. for x in r['rows'])/2 for r in blocks]
        times={name:{key:sum(r['timing'][name][key] for r in rows) for key in ('decisions','choice_decisions','wall_seconds','cpu_seconds','nodes','edges')}
               for name in (group['a'],group['b'])}
        for name in times:
            times[name]['max_wall_seconds']=max(r['timing'][name]['max_wall_seconds'] for r in rows)
        summaries.append({**group,'games':n,'seed_pairs':len(blocks),'wins':counts['win'],'draws':counts['draw'],'losses':counts['loss'],
                          'win_rate':counts['win']/n,'score_rate':sum(score_blocks)/len(blocks),
                          'paired_bootstrap95':bootstrap(win_blocks),'score_bootstrap95':bootstrap(score_blocks),
                          'by_team':{str(t):dict(Counter(r['result'] for r in rows if r['team_a']==t)) for t in (0,1)},
                          'average_turns':sum(r['turns'] for r in rows)/n,'timing':times})
    return {'ruleset':config['ruleset'],'complete':complete,'completed_games':2*len(records),'target_games':len(plan)*config['pairs']*2,
            'groups':summaries,'uncertainty_note':'Bootstrap resamples swapped-team seed blocks. Degenerate empirical intervals are not certainty; 50 seed pairs are an initial benchmark. Search uses extra computation; not a time-matched comparison.'}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,required=True);p.add_argument('--pairs',type=int,default=50)
    p.add_argument('--ruleset',choices=('v0.2','v0.3'),default='v0.2')
    p.add_argument('--seed',type=int,default=73150000);p.add_argument('--depth',type=int,default=2)
    p.add_argument('--samples',type=int,default=2);p.add_argument('--workers',type=int,default=2)
    p.add_argument('--resume',action='store_true');a=p.parse_args()
    if min(a.pairs,a.depth,a.samples,a.workers)<=0:p.error('Budgets must be positive')
    config={'ruleset':a.ruleset,'pairs':a.pairs,'seed':a.seed,'depth':a.depth,'samples':a.samples,'decision_cap':10000}
    prepare(a.out,config,a.resume)
    # An OS-held lock is released after crashes; the file itself may safely remain.
    lock=(a.out/'runner.lock').open('a+b');lock.seek(0)
    if lock.read(1)==b'':lock.write(b'0');lock.flush()
    lock.seek(0)
    import msvcrt
    msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
    records=[];jobs=[];tick=time.perf_counter()
    try:
        for group in groups():
            for i in range(a.pairs):
                seed=a.seed+i;file=a.out/'pairs'/group['id']/f'{seed}.json'
                if file.exists():
                    value=json.loads(file.read_text());audit_pair(value,group,seed,config);records.append(value)
                else:jobs.append((group,seed,config))
        def checkpoint(status):
            atomic_json(a.out/'summary.json',summarize(records,config,status=='complete'))
            atomic_json(a.out/'status.json',{'status':status,'pid':os.getpid(),'completed_games':len(records)*2,
                        'target_games':len(groups())*a.pairs*2,'elapsed_session_seconds':time.perf_counter()-tick,'workers':a.workers})
        checkpoint('running')
        with ProcessPoolExecutor(max_workers=a.workers) as pool:
            futures={pool.submit(play_pair,job):job for job in jobs}
            for future in as_completed(futures):
                group,seed,_=futures[future];value=future.result();audit_pair(value,group,seed,config)
                atomic_json(a.out/'pairs'/group['id']/f'{seed}.json',value);records.append(value)
                if len(records)%5==0 or len(records)==len(groups())*a.pairs:
                    checkpoint('running');print(f'completed={len(records)*2}/{len(groups())*a.pairs*2} games',flush=True)
        # Revalidate identity, coverage and source hashes before claiming completion.
        expected={(g['id'],a.seed+i) for g in groups() for i in range(a.pairs)}
        if {(r['group'],r['seed']) for r in records}!=expected or len(records)!=len(expected):raise ValueError('Incomplete/duplicate pair set')
        prepare(a.out,config,True)
        with (a.out/'games.jsonl').open('w',encoding='utf-8') as f:
            for r in sorted(records,key=lambda r:(r['group'],r['seed'])):
                for row in sorted(r['rows'],key=lambda x:x['team_a']):f.write(json.dumps(row,sort_keys=True)+'\n')
        checkpoint('complete')
        atomic_json(a.out/'audit.json',{'passed':True,'complete_pairs':len(records),'complete_games':2*len(records),
                    'all_cards_conserved':True,'source_hashes_rechecked':True,'private_observation_boundary_checked':True})
    except BaseException as exc:
        atomic_json(a.out/'status.json',{'status':'failed','completed_games':2*len(records),'error':repr(exc)})
        raise
    finally:
        lock.seek(0);msvcrt.locking(lock.fileno(),msvcrt.LK_UNLCK,1);lock.close()


if __name__=='__main__':main()
