"""Decision-level diagnosis of frozen MAPPO against a rule opponent.

Shadow disagreements are not errors by definition. A stratified reservoir of
mismatches is followed by paired single-action replacement rollouts from the
same actual game state. Only the environment knows the true hidden cards;
every continuation policy still sees its legal observation. These retrospective
branches are diagnostic, not training examples or an executable information-set
search policy. Repeated roots from the same game are correlated.
"""
from collections import Counter,defaultdict
from pathlib import Path
import argparse,hashlib,json,random,time
import torch
from sgs2v2.engine import Game
from sgs2v2.agents.baselines.fixed import FixedRuleAgent
from sgs2v2.agents.mappo.agent import MAPPOAgent
from sgs2v2.agents.probability.agent import HeuristicAgent
from experiments.evaluation.expanded_baselines import atomic_json


GLOBAL={'use_savage_assault','use_archery_attack','use_god_salvation','use_amazing_grace'}


def category(obs,a,b):
    phase=obs['phase']
    if phase in ('dying_self','dying_ally'):return 'rescue'
    if phase in ('respond_dodge','respond_kill'):return 'response'
    if phase=='discard':return 'discard'
    if phase=='choose_grace':return 'grace_choice'
    if a['type']==b['type'] and a.get('target')!=b.get('target'):return 'target_choice'
    if a['type']=='end_play':return 'end_earlier_than_rule'
    if b['type']=='end_play':return 'continue_when_rule_stops'
    if a['type'] in GLOBAL or b['type'] in GLOBAL:return 'global_card_choice'
    return 'other_card_choice'


def rollout(root,first,team,actor,rule):
    game=root.clone();game.step(first);decisions=0
    while not game.terminal:
        obs=game.observe(game.current)
        bot=actor if game.players[game.current]['team']==team else rule
        game.step(bot.choose_action(obs));decisions+=1
        if decisions>10000:raise RuntimeError('Counterfactual safety cap')
    value=.5 if game.winner is None else float(game.winner==team)
    return dict(value=value,winner=game.winner,continuation_decisions=decisions,turns=game.turn_count)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--models',type=Path,default=Path('generated_data/expanded_long_tasks_20261215/training'))
    p.add_argument('--pairs',type=int,default=20);p.add_argument('--roots-per-category',type=int,default=8)
    p.add_argument('--seed',type=int,default=79400000)
    p.add_argument('--ruleset',choices=('v0.2','v0.3'),default='v0.2')
    p.add_argument('--opponent',choices=('balanced','fixed'),default='balanced')
    p.add_argument('--checkpoints',type=Path,nargs=3,metavar='ACTOR',help='Actor files for training seeds 11, 22 and 33, in order')
    a=p.parse_args()
    if a.pairs < 1 or a.roots_per_category < 1 or a.seed < 0:p.error('Invalid diagnostic budget or seed')
    a.out.mkdir(parents=True,exist_ok=True)
    if (a.out/'summary.json').exists():raise ValueError('Choose fresh diagnostic output')
    torch.set_num_threads(1);rule=FixedRuleAgent() if a.opponent=='fixed' else HeuristicAgent();started=time.perf_counter()
    phases=defaultdict(Counter);confusion=defaultdict(Counter);opportunities=Counter();selected=Counter();teacher_selected=Counter()
    disagreement_types=Counter();reservoirs=defaultdict(list);seen=Counter();rng=random.Random(20261215)
    games=[];models={};model_hashes={};allied_nodes=Counter()
    def status(state,**extra):atomic_json(a.out/'status.json',dict(status=state,games=len(games),target_games=a.pairs*2*3,elapsed_seconds=time.perf_counter()-started,**extra))
    seeds=(11,22,33)
    paths=a.checkpoints or [a.models/f'centralized_seed{s}'/'actor_latest.pt' for s in seeds]
    for training_seed,path in zip(seeds,paths):
        actor=MAPPOAgent(path);models[training_seed]=actor
        if actor.ruleset!=a.ruleset or actor.metadata.get('seed',training_seed)!=training_seed:
            raise ValueError(f'Checkpoint ruleset or seed mismatch: {path}')
        model_hashes[str(training_seed)]=hashlib.sha256(path.read_bytes()).hexdigest()
        for i in range(a.pairs):
            for team in (0,1):
                game=Game(a.seed+i,ruleset=a.ruleset);expected=Counter(game.card_counts);steps=0
                while not game.terminal:
                    seat=game.current;obs=game.observe(seat)
                    if any(p['hand'] is not None for p in obs['players'] if p['seat']!=seat):raise AssertionError('Hidden information leak')
                    if game.players[seat]['team']==team:
                        action=actor.choose_action(obs)
                        allied_nodes['choice' if len(obs['legal_actions'])>1 else 'forced']+=1
                        if len(obs['legal_actions'])>1:
                            teacher=rule.choose_action(obs);phase=obs['phase'];phases[phase]['choices']+=1
                            selected[action['type']]+=1;teacher_selected[teacher['type']]+=1
                            for kind in {x['type'] for x in obs['legal_actions']}:opportunities[kind]+=1
                            confusion[phase][(action['type'],teacher['type'])]+=1
                            if action==teacher:phases[phase]['same_action']+=1
                            else:
                                phases[phase]['different_action']+=1
                                if action['type']==teacher['type']:phases[phase]['same_type_different_details']+=1
                                kind=category(obs,action,teacher);disagreement_types[kind]+=1
                                key=(training_seed,kind);seen[key]+=1;bucket=reservoirs[key]
                                entry=lambda:(game.clone(),action,teacher,team,dict(training_seed=training_seed,game_seed=a.seed+i,team=team,phase=phase,category=kind,decision=steps,observation=obs))
                                if len(bucket)<a.roots_per_category:bucket.append(entry())
                                else:
                                    slot=rng.randrange(seen[key])
                                    if slot<a.roots_per_category:bucket[slot]=entry()
                    else:action=rule.choose_action(obs)
                    game.step(action);steps+=1
                    if game.card_conservation()!=expected:raise AssertionError('Card conservation')
                    if steps>10000:raise RuntimeError('Game safety cap')
                games.append(dict(training_seed=training_seed,seed=a.seed+i,team=team,result='draw' if game.winner is None else 'win' if game.winner==team else 'loss',decisions=steps))
                if len(games)%10==0:status('collecting');print(f'games={len(games)}/{a.pairs*6}',flush=True)
    roots=[entry for key in sorted(reservoirs) for entry in reservoirs[key]];branches=[]
    for index,(root,action,teacher,team,meta) in enumerate(roots):
        actor=models[meta['training_seed']]
        actual=rollout(root,action,team,actor,rule);alternative=rollout(root,teacher,team,actor,rule)
        branch=dict(**meta,actor_action=action,rule_action=teacher,actor_continuation=actual,rule_replacement_continuation=alternative,rule_minus_actor=alternative['value']-actual['value'])
        branches.append(branch)
        atomic_json(a.out/'branches'/f'{index:04d}.json',branch)
        if (index+1)%10==0:status('counterfactual',completed_roots=index+1,target_roots=len(roots));print(f'paired_roots={index+1}/{len(roots)}',flush=True)
    grouped=[]
    for kind in sorted(disagreement_types):
        subset=[b for b in branches if b['category']==kind]
        grouped.append(dict(category=kind,observed_disagreements=disagreement_types[kind],sampled_roots=len(subset),
            rule_replacement_better=sum(b['rule_minus_actor']>0 for b in subset),actor_better=sum(b['rule_minus_actor']<0 for b in subset),same_outcome=sum(b['rule_minus_actor']==0 for b in subset),
            mean_rule_minus_actor=sum(b['rule_minus_actor'] for b in subset)/len(subset) if subset else None))
    phase_report={phase:dict(c,agreement=c['same_action']/c['choices']) for phase,c in phases.items()}
    summary=dict(games=len(games),opponent=a.opponent,ruleset=a.ruleset,first_seed=a.seed,
        allied_nodes=dict(allied_nodes),models_sha256=model_hashes,phase_report=phase_report,
        action_opportunities=dict(opportunities),actor_selected=dict(selected),rule_selected_on_same_states=dict(teacher_selected),
        confusion={phase:[dict(actor=k[0],rule=k[1],count=v) for k,v in counter.most_common()] for phase,counter in confusion.items()},
        counterfactual_by_category=grouped,paired_roots=len(branches),
        note='Different from rule is not automatically worse. Stratified, capped root samples on actual MAPPO trajectories; one action changes, all continuation policies remain fixed. True state is used by offline simulator only. No aggregate policy win-rate gain may be inferred from these root samples; repeated game roots are correlated.')
    atomic_json(a.out/'games.json',games);atomic_json(a.out/'summary.json',summary)
    status('complete',paired_roots=len(branches));print(json.dumps(dict(phases=phase_report,counterfactual=grouped),indent=2),flush=True)


if __name__=='__main__':main()