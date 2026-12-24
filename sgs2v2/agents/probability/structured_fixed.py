"""Opt-in structural variants of probability-guided fixed rules (v0.3).

No search or learned weights. Uses posterior physical worlds from observations;
unchanged baseline handles responses, discards and non-tactical priorities.
"""
from collections import Counter
from dataclasses import dataclass

from .agent import observe_beliefs
from .belief_fixed import TACTICAL
from .physical_agent import ordered_aoe_value
from .tactical_tuned_fixed import TacticalTunedFixedAgent, TacticalScoreParams
from .tuned_fixed import DelayedScoreParams
from sgs2v2.agents.baselines.fixed import FixedRuleAgent, PRIORITY
from sgs2v2.inference.physical_beliefs import sample_physical_beliefs


@dataclass(frozen=True)
class StructuralParams:
    corrected: bool = True
    open_candidates: bool = False
    joint_order: bool = False
    overflow: bool = False
    ordered_aoe: bool = False
    def __post_init__(self):
        if any(type(x) is not bool for x in vars(self).values()):
            raise ValueError("Structural flags must be boolean")


class StructuredProbabilityFixedAgent(TacticalTunedFixedAgent):
    def __init__(self, structural=None, samples=32, seed=1, deductive=False):
        self.structural=structural or StructuralParams()
        self.deductive=bool(deductive)
        super().__init__(DelayedScoreParams(2.45,2.4,1.25,True),
                         TacticalScoreParams(kill_damage=2.5,aoe_cost=.8),samples,seed,
                         ordered_aoe=self.structural.ordered_aoe)

    def _rescue(self,obs,hands,seat):
        team=obs['players'][seat]['team']
        return any(p['alive'] and p['team']==team and
                   hands.get(p['seat'],{}).get('peach',0)>0 for p in obs['players'])

    def _damage(self,obs,hands,seat):
        p=obs['players'][seat];t=self.tactical_params
        value=t.kill_damage+t.low_hp_bonus*(4-p['hp'])/4
        if p['hp']<=1:value+=.55 if self._rescue(obs,hands,seat) else t.kill_finish_bonus
        return value

    def _cost(self,obs,card):
        cost=self.scorer.card_value(card,obs)
        if not self.structural.overflow or card=='supply_shortage':return cost
        me=obs['players'][obs['viewer']];hand=list(me['hand'] or ())
        if card not in hand or len(hand)<=me['hp']:return cost
        def loss(cards):
            return sum(sorted(self.scorer.base_retention(c,obs) for c in cards)[:max(0,len(cards)-max(0,me['hp']))])
        without=list(hand);without.remove(card)
        return max(0.,cost-max(0.,loss(hand)-loss(without)))

    def score_action(self,obs,action):
        kind=action['type'];worlds=self.last_beliefs.hand_samples
        if not self.structural.corrected or kind not in ('use_kill','use_duel','use_savage_assault','use_archery_attack'):
            base=super().score_action(obs,action)
            if kind in TACTICAL:base+=self.scorer.card_value(kind[4:],obs)-self._cost(obs,kind[4:])
            return base
        viewer=obs['viewer'];own=Counter(obs['players'][viewer]['hand'] or ())
        total=0.;t=self.tactical_params
        for sample in worlds:
            hands=dict(sample);hands[viewer]=own
            if kind=='use_kill':
                seat=action['target']
                total+=(t.forced_dodge_value if hands.get(seat,{}).get('dodge',0)>0 else self._damage(obs,hands,seat))
            elif kind=='use_duel':
                seat=action['target'];a=own['kill'];b=hands.get(seat,{}).get('kill',0)
                # Target responds first: source wins ties. Both expend min(a,b) Kills;
                # if target has more, target spends one extra before source fails.
                if a>=b:
                    total+=self._damage(obs,hands,seat)
                else:
                    total-=t.duel_self_risk*self._damage(obs,hands,viewer)
                    total+=t.forced_dodge_value  # opponent's extra response Kill
            else:
                response='kill' if kind=='use_savage_assault' else 'dodge'
                if self.structural.ordered_aoe:
                    total += ordered_aoe_value(obs, response, hands, t, 1.)
                    continue
                for player in obs['players']:
                    seat=player['seat']
                    if not player['alive'] or seat==viewer:continue
                    sign=1. if player['team']!=obs['team'] else -1.
                    total+=sign*(t.forced_dodge_value if hands.get(seat,{}).get(response,0)>0 else self._damage(obs,hands,seat))
        if not worlds:raise ValueError('No posterior hand samples')
        return total/len(worlds)-self._cost(obs,kind[4:])

    def choose_action(self,obs):
        if not self.structural.open_candidates:
            return super().choose_action(obs)
        if obs.get('ruleset')!='v0.3':raise ValueError('Requires v0.3')
        fixed=FixedRuleAgent.choose_action(self,obs)
        self.last_trace=None
        if obs['phase']!='play':return fixed
        # Automatic prep remains fixed. When fixed recommends a late/non-tactical
        # action, tactics previously excluded by its public-HP filters are still considered.
        tactical_first=min(PRIORITY.index(k) for k in TACTICAL)
        if PRIORITY.index(fixed['type'])<tactical_first:return fixed
        self.last_beliefs=sample_physical_beliefs(obs,self.samples,self.seed+self.decisions*104729,deductive=self.deductive)
        self.decisions+=1
        self.last_card_beliefs=observe_beliefs(obs,mode='history_plus_state')
        self.last_trace=dict(mode='structural',fixed=fixed,chosen=fixed,evaluated=[],rejected_types=[],changed=False)
        scored=[]
        for i,a in enumerate(obs['legal_actions']):
            if a['type'] in TACTICAL:
                value=self.score_action(obs,a)
                scored.append((value,i,a))
                self.last_trace['evaluated'].append(dict(action=a,score=value))
        if self.structural.joint_order:
            choices=[row for row in scored if row[0]>0.]
            best=max(choices,key=lambda row:(row[0],-row[1]))[2] if choices else None
        else:
            best=None
            for kind in PRIORITY:
                choices=[row for row in scored if row[2]['type']==kind]
                if choices:
                    value,_,action=max(choices,key=lambda row:(row[0],-row[1]))
                    if value>0.:best=action;break
                    self.last_trace['rejected_types'].append(kind)
        if best is None:
            remaining=[a for a in obs['legal_actions'] if a['type'] not in TACTICAL]
            best=FixedRuleAgent.choose_action(self,{**obs,'legal_actions':remaining})
        self.last_trace.update(chosen=best,changed=best!=fixed)
        return best
