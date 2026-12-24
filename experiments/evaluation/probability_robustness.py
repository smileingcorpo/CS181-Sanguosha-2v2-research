"""Untrained fixed-scoring x legal evidence, against three frozen opponents.

Prediction truth is read by the evaluator AFTER action selection, never by a policy.
Counterfactual action comparisons use one identical observation/scoring per state.
"""
import argparse
from collections import Counter
from dataclasses import asdict, replace
from pathlib import Path
import time
from sgs2v2.engine import Game, CARD_COUNTS
from sgs2v2.agents.probability.agent import AgentParams, HeuristicAgent, observe_beliefs
from sgs2v2.inference.private_card_knowledge import known_cards_by_seat
from .matched_runner import run_matched

MODES=('deck_prior','state_only','history_plus_state')


def scoring(style):
    if style not in ('original','history_sensitive'):raise ValueError('Unknown fixed-scoring style')
    return AgentParams() if style=='original' else replace(AgentParams(),threat_target_bonus=3.)


def opponent_agent(name):
    return None if name=='random' else HeuristicAgent(replace(AgentParams(),kill_damage=2.6,low_hp_bonus=3.4)) if name=='aggressive' else HeuristicAgent()


def probability_diagnostic(game,obs,params):
    beliefs={mode:observe_beliefs(obs,mode=mode) for mode in MODES}
    choices={mode:HeuristicAgent(params,inference_mode=mode).choose_action(obs) for mode in MODES}
    known=known_cards_by_seat(obs.get('log',[]),obs['viewer'])
    counts={'audit_states':1,'state_vs_history_changed_action':int(choices['state_only']!=choices['history_plus_state']),
            'prior_vs_state_changed_action':int(choices['deck_prior']!=choices['state_only']),
            'states_with_exact_known_cards':int(any(v for s,v in known.items() if s!=obs['viewer']))}
    brier={mode:{'sum':0.,'n':0} for mode in MODES}
    for target in beliefs['deck_prior']:
        truth=Counter(game.players[target]['hand'])
        for card in CARD_COUNTS:
            label=float(truth[card]>0)
            for mode in MODES:
                brier[mode]['sum']+=(beliefs[mode][target][card]-label)**2
                brier[mode]['n']+=1
    return counts,brier


def play(job):
    game=Game(job['seed']);params=scoring(job['style'])
    candidate=HeuristicAgent(params,inference_mode=job['mode']);rival=opponent_agent(job['opponent'])
    decisions=0;candidate_decisions=0;seconds=0.;counts=Counter()
    brier={m:{'sum':0.,'n':0} for m in MODES}
    while not game.terminal:
        obs=game.observe(game.current)
        if game.players[game.current]['team']==job['candidate_team']:
            tick=time.perf_counter();action=candidate.choose_action(obs);seconds+=time.perf_counter()-tick
            candidate_decisions+=1
            if candidate_decisions%8==0:
                diagnostic,errors=probability_diagnostic(game,obs,params);counts.update(diagnostic)
                for mode in MODES:
                    brier[mode]['sum']+=errors[mode]['sum'];brier[mode]['n']+=errors[mode]['n']
        else:action=rival.choose_action(obs) if rival else game.policy_rng.choice(obs['legal_actions'])
        game.step(action);decisions+=1
        if decisions>10000:raise RuntimeError('Decision cap is an error, not a draw')
    outcome='draw' if game.winner is None else 'win' if game.winner==job['candidate_team'] else 'loss'
    return {'group':f"{job['style']}/{job['mode']} vs {job['opponent']}",'seed':job['seed'],
            'candidate_team':job['candidate_team'],'result':outcome,'score':{'win':1.,'draw':.5,'loss':0.}[outcome],
            'candidate_seconds':seconds,'candidate_decisions':candidate_decisions,'turns':game.turn_count,
            'diagnostics':dict(counts),'brier_audit':brier}


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--pairs',type=int,default=100);p.add_argument('--seed',type=int,default=98000000)
    p.add_argument('--workers',type=int,default=2);p.add_argument('--resume',action='store_true');a=p.parse_args()
    if a.pairs<=0 or a.workers<=0:p.error('pairs/workers must be positive')
    config={'pairs':a.pairs,'seed':a.seed,'modes':MODES,'styles':{s:asdict(scoring(s)) for s in ('original','history_sensitive')},
            'opponents':['random','balanced','aggressive'],'audit_every':8,
            'note':'No calibrator, learned policy, rollout or search; all scoring constants frozen before new evaluation'}
    # JSON round-trip normalizes tuples to lists for strict resume checking.
    import json
    config=json.loads(json.dumps(config))
    jobs=[{'style':style,'mode':mode,'opponent':opponent,'seed':a.seed+i,'candidate_team':team}
          for style in config['styles'] for mode in MODES for opponent in config['opponents'] for i in range(a.pairs) for team in (0,1)]
    rows=run_matched(a.out,config,jobs,play,a.workers,a.resume)
    from .matched_runner import atomic_json
    pooled={}
    for row in rows:
        group=pooled.setdefault(row['group'],{'counts':Counter(),'brier':{m:{'sum':0.,'n':0} for m in MODES}})
        group['counts'].update(row['diagnostics'])
        for mode in MODES:
            group['brier'][mode]['sum']+=row['brier_audit'][mode]['sum'];group['brier'][mode]['n']+=row['brier_audit'][mode]['n']
    for group in pooled.values():
        group['counts']=dict(group['counts'])
        for error in group['brier'].values():error['mean']=error['sum']/max(1,error['n'])
    atomic_json(a.out/'information_diagnostics.json',pooled)
    from experiments.visualization.plot_research import plot_research
    plot_research(a.out,'probability')


if __name__=='__main__':main()
