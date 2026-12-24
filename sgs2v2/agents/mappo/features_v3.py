from collections import Counter
import numpy as np
from sgs2v2.engine import PHYSICAL_CARD_COUNTS
from sgs2v2.physical import known_physical_cards_by_seat
from sgs2v2.agents.probability.agent import _distance
FEATURE_VERSION=3
CARDS=tuple(PHYSICAL_CARD_COUNTS)
SUITS=('spade','heart','club','diamond')
PHASES=('play','discard','respond_dodge','dying_self','dying_ally','respond_kill','choose_grace','judgment')
ACTION_TYPES=('use_kill','use_peach','use_draw2','use_dismantle','use_steal','equip','end_play','discard','play_dodge','play_rescue_peach','pass','use_duel','use_savage_assault','use_archery_attack','use_god_salvation','use_amazing_grace','play_response_kill','choose_grace','use_indulgence','use_supply_shortage','use_lightning')
CHOICES=('random_hand','weapon','offensive_horse','defensive_horse')
SLOTS=('weapon','offensive_horse','defensive_horse')
IDENTITIES=sum(PHYSICAL_CARD_COUNTS.values())
OBS_DIM=22+len(CARDS)+4*(45+2*len(CARDS))+13+2*len(CARDS)+43+8+2*IDENTITIES
CRITIC_DIM=OBS_DIM+4*(len(CARDS)+len(SUITS)+13)
ACTION_DIM=len(ACTION_TYPES)+4+len(CHOICES)+len(SLOTS)+2*len(CARDS)
def onehot(v,choices):return [float(v==x) for x in choices]
def counts(cards):
    kind=lambda c:c.get('kind') if isinstance(c,dict) else getattr(c,'kind',c)
    counter=Counter(kind(c) for c in cards or ())
    return [counter[c]/8. for c in CARDS]
def hist(values,choices):
    counter=Counter(values)
    return [counter[x]/8. for x in choices]
def _identity_masks(obs):
    inventory=obs.get('physical_inventory',())
    if len(inventory)!=IDENTITIES:raise ValueError('v0.3 inventory size mismatch')
    known=known_physical_cards_by_seat(obs.get('log',()),obs['viewer'])
    visible=list(obs.get('hand_details',()))+list(obs.get('discard_details',()))
    visible+=list(obs.get('resolving_details',()))+list(obs.get('public_pool_details',()))
    visible += [x for area in obs.get('judgment_areas',{}).values() for x in area]
    for p in obs['players']:visible += [x for x in p.get('equipment_details',{}).values() if x]
    unavailable={x['card_id'] for x in visible}
    unavailable.update(c.card_id for cards in known.values() for c in cards.values())
    unseen=[float(x['card_id'] not in unavailable) for x in inventory]
    discard={x['card_id'] for x in obs.get('discard_details',())}
    return unseen+[float(x['card_id'] in discard) for x in inventory]
def encode_observation(obs):
    if obs.get('ruleset')!='v0.3':raise ValueError('Feature v3 requires ruleset v0.3')
    viewer=obs['viewer'];known=known_physical_cards_by_seat(obs.get('log',()),viewer)
    result=[obs['turn_count']/200.,obs['active_uses']/10.,float(obs['kills_used']),obs['deck_count']/79.]
    result+=onehot(obs['phase'],PHASES)+onehot(viewer,range(4))
    result+=onehot(obs['current_player'],range(4))+onehot(obs['team'],range(2))+counts(obs['discard_pile'])
    for p in obs['players']:
        seat=p['seat']
        if seat==viewer:
            infos=obs.get('hand_details',());kinds=[x['kind'] for x in infos]
            suits=[x['suit'] for x in infos];ranks=[x['rank'] for x in infos]
        else:
            held=list(known.get(seat,{}).values());kinds=[c.kind for c in held]
            suits=[c.suit for c in held];ranks=[c.rank for c in held]
        known_kinds=Counter(kinds) if seat!=viewer else Counter()
        result += [p['hp']/4.,float(p['alive']),p['hand_count']/16.,float(seat==viewer),float(p['team']==obs['team']),float(seat==obs['current_player'])]
        result += [float(p['equipment'][s] is not None) for s in SLOTS]
        result += counts(p['hand'] if seat==viewer else ())+[known_kinds[c]/8. for c in CARDS]
        result += hist(suits,SUITS)+hist(ranks,range(1,14))+counts(p.get('judgment_area',()))
        distance=_distance(obs,viewer,seat) if seat!=viewer and p['alive'] else 0
        result += [distance/4.,(2. if p['equipment']['weapon'] else 1.)/4.]
    pending=obs.get('pending') or {}
    for role in ('attacker','target','victim'):result+=onehot(pending.get(role),range(4))
    result += [float(pending.get('self_passed',False))]
    result += counts(obs.get('public_pool',()))+counts(obs.get('resolving',()))
    effect=obs.get('effect') or {}
    result+=onehot(effect.get('kind'),('kill','duel','savage_assault','archery_attack','amazing_grace','god_salvation'))
    for role in ('source','turn_owner','responder','opponent'):result+=onehot(effect.get(role),range(4))
    targets=effect.get('targets',[])
    for i in range(4):result+=onehot(targets[i] if i<len(targets) else None,range(4))
    result+=onehot(effect.get('index'),range(5));context=obs.get('turn_context') or {}
    result+=onehot(context.get('seat'),range(4))
    result += [float(bool(context.get('first_turn'))),float(bool(context.get('waiting_for_rescue'))),float(obs.get('skip_draw',False)),float(obs.get('skip_play',False))]
    result+=_identity_masks(obs)
    array=np.asarray(result,dtype=np.float32)
    assert array.shape==(OBS_DIM,),(array.shape,OBS_DIM)
    return array
def encode_critic(game,obs,mode='centralized',actor_features=None):
    if mode not in ('centralized','local'):raise ValueError('Unknown critic information mode')
    local=encode_observation(obs) if actor_features is None else actor_features
    private=[]
    for p in game.players:
        hand=p['hand'] if mode=='centralized' else ()
        private+=counts(hand)+hist([c.suit for c in hand],SUITS)+hist([c.rank for c in hand],range(1,14))
    return np.concatenate((local,np.asarray(private,dtype=np.float32)))
def encode_action(action):
    if action['type'] not in ACTION_TYPES:raise ValueError('Unsupported v0.3 action: '+action['type'])
    result=onehot(action['type'],ACTION_TYPES)+onehot(action.get('target'),range(4))
    result+=onehot(action.get('choice'),CHOICES)+onehot(action.get('slot'),SLOTS)
    result+=onehot(action.get('card'),CARDS)+counts(action.get('cards',()))
    return np.asarray(result,dtype=np.float32)
def encode_actions(obs):
    if not obs['legal_actions']:raise ValueError('No legal actions')
    return np.stack([encode_action(action) for action in obs['legal_actions']])
