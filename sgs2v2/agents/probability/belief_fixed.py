from sgs2v2.agents.baselines.fixed import FixedRuleAgent
from sgs2v2.agents.probability.agent import observe_beliefs
from sgs2v2.agents.probability.physical_agent import PhysicalProbabilityAgent
from sgs2v2.inference.physical_beliefs import sample_physical_beliefs
TACTICAL={'use_kill','use_duel','use_savage_assault','use_archery_attack','use_indulgence','use_supply_shortage','use_lightning'}
class BeliefGuidedFixedRuleAgent(FixedRuleAgent):
    def __init__(self,samples=24,seed=1):
        if type(samples) is not int or samples<=0:raise ValueError('samples must be positive')
        self.samples=samples;self.seed=seed;self.decisions=0
        self.scorer=PhysicalProbabilityAgent(samples=samples,seed=seed,joint_aoe=True)
        self.last_beliefs=None
    def choose_action(self,obs):
        if obs.get('ruleset')!='v0.3':raise ValueError('Policy requires ruleset v0.3')
        action=super().choose_action(obs)
        if action['type'] not in TACTICAL:return action
        seed=self.seed+self.decisions*104729;self.decisions+=1
        self.last_beliefs=sample_physical_beliefs(obs,self.samples,seed)
        card_beliefs=observe_beliefs(obs,mode='history_plus_state')
        legal=list(obs['legal_actions']);excluded=set()
        while action['type'] in TACTICAL and action['type'] not in excluded:
            kind=action['type'];choices=[a for a in legal if a['type']==kind]
            scores=[(self.scorer.score_physical_action(obs,a,card_beliefs,self.last_beliefs),i,a)
                    for i,a in enumerate(choices)]
            value,_,best=max(scores,key=lambda row:(row[0],-row[1]))
            if value>0.:return best
            excluded.add(kind);remaining=[a for a in legal if a['type'] not in excluded]
            if not remaining:return super().choose_action(obs)
            action=super().choose_action({**obs,'legal_actions':remaining})
        return action
