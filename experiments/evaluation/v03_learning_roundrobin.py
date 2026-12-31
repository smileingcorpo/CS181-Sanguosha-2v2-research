"""Common-seed v0.3 MAPPO matchups against probability and ISMCTS."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
import os
from pathlib import Path
import time
import torch

from experiments.evaluation.benchmark_belief_rollout import summarize, validate_swapped_rows
from sgs2v2.engine import Game
from sgs2v2.agents.baselines.fixed import FixedRuleAgent
from sgs2v2.agents.probability.agent import HeuristicAgent
from sgs2v2.agents.probability.structured_fixed import StructuredProbabilityFixedAgent, StructuralParams
from sgs2v2.agents.mcts.guided import RuleGuidedInformationSetMCTSAgent
from sgs2v2.agents.mcts.enhanced import EnhancedInformationSetMCTSAgent
from sgs2v2.agents.mappo.agent import MAPPOAgent

PAIR_SEED_START = 112000000
POLICIES = ('fixed','probability_balanced','probability_structure_111',
            'mcts_prior_b1024','mcts_enhanced_b1024','mappo_control','mappo_target_context')
PAIRINGS = tuple((a,b) for a,b in (
    ('fixed','mappo_control'),('fixed','mappo_target_context'),
    ('probability_balanced','mappo_control'),('probability_balanced','mappo_target_context'),
    ('probability_structure_111','mappo_control'),('probability_structure_111','mappo_target_context'),
    ('mcts_prior_b1024','mappo_control'),('mcts_prior_b1024','mappo_target_context'),
    ('mcts_enhanced_b1024','mappo_control'),('mcts_enhanced_b1024','mappo_target_context'),
    ('mappo_control','mappo_target_context')))
TRAINING_SEEDS = (11, 22, 33)
_ACTORS = {}


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1<<20),b''): h.update(block)
    return h.hexdigest()


def atomic_json(path,obj):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(obj,indent=2,allow_nan=False),encoding='utf-8');tmp.replace(path)


def policy(name, seat_seed, train_seed):
    if name=='fixed': return FixedRuleAgent()
    if name=='probability_balanced': return HeuristicAgent()
    if name=='probability_structure_111':
        return StructuredProbabilityFixedAgent(StructuralParams(corrected=True,open_candidates=True,
            joint_order=False,overflow=True),samples=32,seed=seat_seed)
    if name=='mcts_prior_b1024':
        return RuleGuidedInformationSetMCTSAgent(budget=1024,horizon=24,seed=seat_seed,
            evaluator='material',root_prior_strength=1.)
    if name=='mcts_enhanced_b1024':
        return EnhancedInformationSetMCTSAgent(budget=1024,horizon=24,seed=seat_seed,
            evaluator='material_judgment',root_prior_strength=1.,deductive=True,prior_ordered_expansion=True)
    variant={'mappo_control':'control','mappo_target_context':'target_context'}.get(name)
    if variant:
        return _ACTORS[(variant,train_seed)]
    raise ValueError(name)


def play(seed, team_a, name_a, name_b, train_seed, *, make_policy=policy, mcts_budget=1024):
    game=Game(seed,ruleset='v0.3'); agents={}
    for seat,p in enumerate(game.players):
        name=name_a if p['team']==team_a else name_b
        agents[seat]=make_policy(name,seed*1009+seat*7919,train_seed)
    expected=Counter(game.card_counts)
    steps=0; started=time.perf_counter(); elapsed=[0.,0.]; decisions=[0,0]
    while not game.terminal:
        obs=game.observe(game.current)
        seat=game.current
        if any(p['hand'] is not None for p in obs['players'] if p['seat']!=seat):
            raise AssertionError('Opponent hand leaked to observation')
        bot=agents[seat]; tick=time.perf_counter()
        action=bot.choose_action(obs)
        side=int(game.players[seat]['team']!=team_a)
        elapsed[side]+=time.perf_counter()-tick;decisions[side]+=1
        if isinstance(bot,(RuleGuidedInformationSetMCTSAgent,EnhancedInformationSetMCTSAgent)):
            expected_budget=mcts_budget if len(obs['legal_actions'])>1 else 0
            if bot.last_stats.engine_steps!=expected_budget:raise AssertionError('Search budget mismatch')
        if action not in obs['legal_actions']:raise AssertionError(f'Illegal action {action}')
        game.step(action);steps+=1
        if steps>10000:raise RuntimeError('Game decision cap exceeded')
    if game.card_conservation()!=expected:raise AssertionError('Card conservation failed')
    outcome='draw' if game.winner is None else 'win' if game.winner==team_a else 'loss'
    return dict(seed=seed,candidate_team=team_a,result=outcome,
        score={'win':1.,'draw':.5,'loss':0.}[outcome],turns=game.turn_count,
        candidate_decisions=decisions[0],candidate_seconds=elapsed[0],
        opponent_decisions=decisions[1],opponent_seconds=elapsed[1],
        elapsed_seconds=time.perf_counter()-started)


def load_actors(paths, hashes):
    torch.set_num_threads(1)
    for (variant, train_seed), cp in paths.items():
        key=f'{variant}/seed_{train_seed}'
        if sha(cp)!=hashes[key]:raise ValueError(f'Checkpoint changed: {cp}')
        bot=MAPPOAgent(cp)
        version=3 if variant=='control' else 4
        if bot.ruleset!='v0.3' or bot.codec.FEATURE_VERSION!=version or bot.metadata.get('seed')!=train_seed or bot.metadata.get('selection_split')!='validation_only':
            raise ValueError(f'Checkpoint identity mismatch: {cp}')
        _ACTORS[(variant,train_seed)]=bot


def play_pair(a,b,seed,train_seed):
    return dict(policy_a=a,policy_b=b,seed=seed,mappo_training_seed=train_seed,
        rows=[play(seed,t,a,b,train_seed) for t in (0,1)])


def validate_pair(record,a,b,seed,train_seed):
    expected=dict(policy_a=a,policy_b=b,seed=seed,mappo_training_seed=train_seed)
    if any(record.get(k)!=v for k,v in expected.items()):raise ValueError('Pair identity mismatch')
    validate_swapped_rows(record['rows'],seed)
    for row in record['rows']:
        if row['result'] not in ('win','loss','draw') or row['score']!={'win':1.,'loss':0.,'draw':.5}[row['result']]:
            raise ValueError('Invalid pair outcome')


def source_hashes():
    root=Path(__file__).resolve().parents[2]
    files=[*root.joinpath('sgs2v2').rglob('*.py'),Path(__file__).resolve(),
           root/'experiments/evaluation/benchmark_belief_rollout.py']
    return {p.relative_to(root).as_posix():sha(p) for p in sorted(files)}


def main():
    import argparse
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,required=True);p.add_argument('--pairs',type=int,default=102)
    p.add_argument('--seed',type=int,default=PAIR_SEED_START);p.add_argument('--workers',type=int,default=4)
    for label,variant in (('control','control'),('target','target_context')):
        p.add_argument(f'--{label}-dir',type=Path,default=Path('generated_data/v03_mappo_target_context/training')/variant)
    args=p.parse_args()
    if args.pairs<3 or args.pairs%3 or args.seed<0 or args.workers<1:p.error('Use a positive multiple of three pairs and positive workers')
    paths={(variant,s):root.resolve()/f'seed_{s}'/'actor_best_validation.pt'
           for variant,root in (('control',args.control_dir),('target_context',args.target_dir)) for s in TRAINING_SEEDS}
    hashes={f'{v}/seed_{s}':sha(cp) for (v,s),cp in paths.items()}
    load_actors(paths,hashes)
    out=args.out.resolve();out.mkdir(parents=True,exist_ok=True)
    identity=dict(ruleset='v0.3',pairs=args.pairs,seed_start=args.seed,policies=list(POLICIES),
        pairings=[list(m) for m in PAIRINGS],pairing='same seed, candidate team swapped',
        mappo_assignment='pair offset modulo three maps to matched training seeds 11/22/33',
        mcts_budget=1024,mcts_horizon=24,checkpoint_sha256=hashes,source_sha256=source_hashes())
    manifest=out/'manifest.json'
    lock=out/'runner.lock'
    with lock.open('x',encoding='ascii') as f:f.write(str(os.getpid()))
    started=time.perf_counter()
    status=out/'status.json'
    try:
        if manifest.exists():
            if json.loads(manifest.read_text(encoding='utf-8'))!=identity:
                raise ValueError('Existing manifest differs; use fresh output')
        else:
            if any(f!=lock for f in out.iterdir()):raise ValueError('Output not empty without manifest')
            atomic_json(manifest,identity)
        jobs=[]; target=args.pairs*len(PAIRINGS); done=0
        for a,b in PAIRINGS:
            for k in range(args.pairs):
                seed=args.seed+k;train_seed=TRAINING_SEEDS[k%3]
                path=out/'pairs'/f'{a}_vs_{b}'/f'{seed}.json'
                if path.exists():
                    validate_pair(json.loads(path.read_text()),a,b,seed,train_seed);done+=1
                else:jobs.append((a,b,seed,train_seed,path))
        atomic_json(status,dict(status='running',completed_pairs=done,target_pairs=target))
        if jobs:
            with ProcessPoolExecutor(max_workers=args.workers,initializer=load_actors,initargs=(paths,hashes)) as pool:
                pending={pool.submit(play_pair,*job[:-1]):job for job in jobs}
                for future in as_completed(pending):
                    a,b,seed,train_seed,path=pending[future]
                    record=future.result();validate_pair(record,a,b,seed,train_seed)
                    atomic_json(path,record);done+=1
                    if done%5==0:atomic_json(status,dict(status='running',completed_pairs=done,target_pairs=target,elapsed_seconds=time.perf_counter()-started))
        reports=[]
        for a,b in PAIRINGS:
            rows=[]; by_train={s:Counter() for s in TRAINING_SEEDS}
            for k in range(args.pairs):
                seed=args.seed+k;train_seed=TRAINING_SEEDS[k%3]
                record=json.loads((out/'pairs'/f'{a}_vs_{b}'/f'{seed}.json').read_text())
                validate_pair(record,a,b,seed,train_seed)
                rows.extend(record['rows']);by_train[train_seed].update(r['result'] for r in record['rows'])
            r=summarize(rows,args.seed)
            r.update(policy_a=a,policy_b=b,by_mappo_training_seed=by_train,
                opponent_seconds_per_decision=sum(row['opponent_seconds'] for row in rows)/sum(row['opponent_decisions'] for row in rows))
            reports.append(r)
        if source_hashes()!=identity['source_sha256']:raise RuntimeError('Source changed during evaluation')
        atomic_json(out/'summary.json',dict(complete=True,results=reports,elapsed_seconds=time.perf_counter()-started))
        lines=['# v0.3 MAPPO paired benchmark','',
               'Both team assignments use the same game seed. Intervals resample game-seed pairs with the trained models fixed.',
               '', '| A vs B | Games | A wins | Draws | A losses | A win rate | A score rate |',
               '|---|---:|---:|---:|---:|---:|---:|']
        for r in reports:
            lines.append(f"| {r['policy_a']} vs {r['policy_b']} | {r['games']} | {r['wins']} | {r['draws']} | {r['losses']} | {r['win_rate']:.1%} | {r['score_rate']:.1%} |")
        (out/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
        atomic_json(status,dict(status='complete',completed_pairs=target,target_pairs=target,elapsed_seconds=time.perf_counter()-started))
    except BaseException as exc:
        atomic_json(status,dict(status='failed',error=repr(exc)));raise
    finally:lock.unlink(missing_ok=True)


if __name__=='__main__':main()
