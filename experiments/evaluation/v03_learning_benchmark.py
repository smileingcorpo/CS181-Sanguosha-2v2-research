from collections import Counter
from itertools import combinations
from pathlib import Path
import argparse
import hashlib
import json
import os
import time
import torch
from sgs2v2.engine import Game
from sgs2v2.agents.baselines.fixed import FixedRuleAgent
from sgs2v2.agents.probability.belief_fixed import BeliefGuidedFixedRuleAgent
from sgs2v2.agents.mappo.agent import MAPPOAgent
from sgs2v2.agents.paper_vdma.agent import PaperVDMAAgent
from sgs2v2.agents.paper_vdma.networks import RecurrentActor
from experiments.evaluation.benchmark_belief_rollout import summarize, validate_swapped_rows
POLICIES=('fixed','belief_fixed','mappo','vdma')
PAIRS=tuple({'id':a+'_vs_'+b,'a':a,'b':b} for a,b in combinations(POLICIES,2))
def sha(path):
    digest=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(1048576),b''):digest.update(block)
    return digest.hexdigest()
def source_hashes():
    root=Path(__file__).resolve().parents[2]
    files=['experiments/evaluation/v03_learning_benchmark.py','sgs2v2/engine.py',
           'sgs2v2/expanded.py','sgs2v2/physical.py','sgs2v2/agents/mappo/features_v3.py',
           'sgs2v2/agents/mappo/agent.py','sgs2v2/agents/mappo/networks.py',
           'sgs2v2/agents/mappo/features.py','sgs2v2/agents/mappo/features_target.py',
           'sgs2v2/agents/baselines/fixed.py','sgs2v2/agents/probability/agent.py',
           'sgs2v2/agents/probability/belief_fixed.py','sgs2v2/agents/probability/physical_agent.py',
           'sgs2v2/inference/physical_beliefs.py','sgs2v2/inference/belief_sampling.py',
           'sgs2v2/inference/private_card_knowledge.py','sgs2v2/agents/paper_vdma/agent.py',
           'sgs2v2/agents/paper_vdma/networks.py']
    return {name:sha(root/name) for name in files}
def atomic_json(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix(path.suffix+'.tmp')
    temp.write_text(json.dumps(value,indent=2,allow_nan=False),encoding='utf-8')
    temp.replace(path)
def prepare(out,config):
    out.mkdir(parents=True,exist_ok=True);manifest=out/'manifest.json'
    if manifest.exists():
        if json.loads(manifest.read_text(encoding='utf-8'))!=config:raise ValueError('Config or checkpoint hash mismatch')
    elif any(out.iterdir()):raise ValueError('Output has files but no manifest')
    else:atomic_json(manifest,config)
def load_models(mappo_path,vdma_path):
    mappo=MAPPOAgent(mappo_path)
    payload=torch.load(vdma_path,map_location='cpu',weights_only=True)
    if payload.get('feature_version')!=3 or payload.get('ruleset')!='v0.3':
        raise ValueError('VDMA checkpoint is not v0.3')
    actor=RecurrentActor(payload['hidden'],3);actor.load_state_dict(payload['actor']);actor.eval()
    return {'mappo':mappo,'vdma':actor}
def new_agent(name,seat_seed,models):
    if name=='fixed':return FixedRuleAgent()
    if name=='belief_fixed':return BeliefGuidedFixedRuleAgent(samples=24,seed=seat_seed)
    if name=='mappo':return models['mappo']
    if name=='vdma':return PaperVDMAAgent(actor=models['vdma'])
    raise ValueError(name)
def play_game(policy_a,policy_b,seed,team_a,models):
    started=time.perf_counter();game=Game(seed,ruleset='v0.3');agents={};timing=Counter();actions=Counter();steps=0
    for seat,player in enumerate(game.players):
        name=policy_a if player['team']==team_a else policy_b
        agents[seat]=new_agent(name,seed*1009+seat*7919,models)
    while not game.terminal:
        seat=game.current;obs=game.observe(seat)
        if any(p['hand'] is not None for p in obs['players'] if p['seat']!=seat):raise AssertionError('Hidden hand leak')
        tick=time.perf_counter();action=agents[seat].choose_action(obs);elapsed=time.perf_counter()-tick
        if action not in obs['legal_actions']:raise AssertionError('Illegal action')
        if game.players[seat]['team']==team_a:
            timing['candidate_seconds']+=elapsed;timing['candidate_decisions']+=1
            actions[action['type']]+=1
        game.step(action);steps+=1
        if steps>10000:raise RuntimeError('Decision cap exceeded')
    result='draw' if game.winner is None else 'win' if game.winner==team_a else 'loss'
    if sum(game.card_conservation().values())!=79:raise AssertionError('Card conservation failed')
    return {'seed':seed,'candidate_team':team_a,'result':result,
            'score':{'win':1.,'draw':.5,'loss':0.}[result],'turns':game.turn_count,
            'candidate_decisions':timing['candidate_decisions'],
            'candidate_seconds':timing['candidate_seconds'],'candidate_actions':dict(actions),
            'elapsed_seconds':time.perf_counter()-started}
def play_pair(group,seed,models):
    return {'group':group['id'],'policy_a':group['a'],'policy_b':group['b'],'seed':seed,
            'rows':[play_game(group['a'],group['b'],seed,team,models) for team in (0,1)]}
def validate_completed_pair(record, group, seed):
    identity = {'group': group['id'], 'policy_a': group['a'], 'policy_b': group['b'], 'seed': seed}
    if any(record.get(key) != value for key, value in identity.items()):
        raise ValueError('Corrupt or mismatched completed pair')
    rows = record.get('rows', [])
    validate_swapped_rows(rows, seed)
    result_score = {'win': 1., 'draw': .5, 'loss': 0.}
    for row in rows:
        result = row.get('result')
        if result not in result_score or row.get('score') != result_score[result]:
            raise ValueError('Invalid result or score in completed pair')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--mappo',type=Path,required=True)
    parser.add_argument('--vdma',type=Path,required=True)
    parser.add_argument('--pairs',type=int,default=100)
    parser.add_argument('--seed',type=int,default=88700000)
    args=parser.parse_args()
    if args.pairs<2 or args.seed<0:parser.error('Use at least two seed pairs and a nonnegative seed')
    if not args.mappo.is_file() or not args.vdma.is_file():parser.error('Both Actor checkpoints must exist')
    mappo_payload=torch.load(args.mappo,map_location='cpu',weights_only=True)
    if mappo_payload.get('feature_version') not in (3,4) or mappo_payload.get('ruleset')!='v0.3':
        raise ValueError('MAPPO checkpoint is not v0.3')
    out=args.out.resolve()
    config={'ruleset':'v0.3','pairs':args.pairs,'seed_start':args.seed,'groups':list(PAIRS),
            'policies':list(POLICIES),'belief_samples':24,'mappo_sha256':sha(args.mappo),
            'vdma_sha256':sha(args.vdma),'source_sha256':source_hashes(),
            'paired_swapped_seats':True}
    prepare(out,config)
    lock=out/'benchmark.lock'
    lock_handle=lock.open('a+b');lock_handle.seek(0)
    if lock_handle.read(1)==b'':lock_handle.write(b'0');lock_handle.flush()
    lock_handle.seek(0)
    import msvcrt
    msvcrt.locking(lock_handle.fileno(),msvcrt.LK_NBLCK,1)
    torch.set_num_threads(1);models=load_models(args.mappo,args.vdma)
    records=[];started=time.perf_counter()
    try:
        for group in PAIRS:
            group_records=[]
            for offset in range(args.pairs):
                seed=args.seed+offset
                path=out/'pairs'/group['id']/(str(seed)+'.json')
                existing = path.exists()
                if existing:record=json.loads(path.read_text(encoding='utf-8'))
                else:record=play_pair(group,seed,models)
                validate_completed_pair(record,group,seed)
                if not existing:atomic_json(path,record)
                group_records.append(record);records.append(record)
                if len(records)%5==0:
                    atomic_json(out/'status.json',{'status':'running','completed_seed_pairs':len(records),
                                'target_seed_pairs':len(PAIRS)*args.pairs,'elapsed_seconds':time.perf_counter()-started})
            rows=[row for record in group_records for row in record['rows']]
            atomic_json(out/('summary_'+group['id']+'.json'),summarize(rows,args.seed))
        atomic_json(out/'status.json',{'status':'complete','completed_seed_pairs':len(records),
                    'target_seed_pairs':len(PAIRS)*args.pairs,'elapsed_seconds':time.perf_counter()-started})
        atomic_json(out/'summary.json',{'config':config,'groups':[
            json.loads((out/('summary_'+g['id']+'.json')).read_text(encoding='utf-8')) for g in PAIRS]})
    finally:
        msvcrt.locking(lock_handle.fileno(),msvcrt.LK_UNLCK,1)
        lock_handle.close()
if __name__=='__main__':main()
