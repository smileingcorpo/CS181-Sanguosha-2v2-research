"""Local spectator UI for the simplified 2v2 Sanguosha game.

Run from repository root: python -B -m viewer.server
"""
from __future__ import annotations
import json, random, threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse
from sgs2v2.engine import Game
from sgs2v2.agents.baselines import FixedRuleAgent
from sgs2v2.agents.mcts.enhanced import EnhancedInformationSetMCTSAgent
from sgs2v2.agents.mcts.guided import RuleGuidedInformationSetMCTSAgent
from sgs2v2.agents.probability.agent import HeuristicAgent, observe_beliefs
from sgs2v2.agents.probability.structured_fixed import StructuralParams, StructuredProbabilityFixedAgent
from sgs2v2.agents.rollout.agent import BeliefRolloutAgent
from sgs2v2.agents.search.agent import BeliefSearchAgent

ROOT=Path(__file__).resolve().parent
CARD={"kill":"Kill","dodge":"Dodge","peach":"Peach","draw2":"Draw Two","dismantle":"Dismantle","steal":"Steal","weapon":"Weapon","offensive_horse":"Offensive Horse","defensive_horse":"Defensive Horse"}
CARD.update(duel="Duel",savage_assault="Savage Assault",archery_attack="Archery Attack",god_salvation="God Salvation",amazing_grace="Amazing Grace")
CARD.update(indulgence="Indulgence",supply_shortage="Supply Shortage",lightning="Lightning")
PHASE={"play":"Play phase","discard":"Discard phase","respond_dodge":"Respond to Kill (Dodge)","dying_self":"Rescue yourself","dying_ally":"Rescue teammate","judgment":"Automatic judgment"}
PHASE.update(respond_kill="Respond with Kill",choose_grace="Choose a public card",respond_dodge="Respond with Dodge")
KIND={"use_kill":"Play Kill","use_peach":"Play Peach","use_draw2":"Play Draw Two","use_dismantle":"Play Dismantle","use_steal":"Play Steal","equip":"Equip","end_play":"End play phase","discard":"Discard cards","play_dodge":"Play Dodge","play_rescue_peach":"Rescue with Peach","pass":"Pass"}
KIND.update({"use_"+c:"Play "+CARD[c] for c in ("duel","savage_assault","archery_attack","god_salvation","amazing_grace")})
KIND.update({"use_"+c:"Play "+CARD[c] for c in ("indulgence","supply_shortage","lightning")})
KIND.update(play_response_kill="Respond with Kill",choose_grace="Choose public card")
ALGO={
"heuristic":{"name":"Heuristic action scoring + probability inference","steps":["1. Read only the acting player's hand, public HP/equipment/hand counts, discard pile, and visible history.","2. Estimate unseen card probabilities under the selected information mode: deck prior; visible card depletion; or visible depletion plus known cards from history.","3. Enumerate every legal action supplied by the rules engine. Range, phase, and response legality are enforced by the engine.","4. Assign each legal action a hand-designed weighted utility: damage, low-HP/finishing and rescue chances, Dodge probability, card draw, disruption, equipment, and card conservation.","5. Choose the highest-scoring action; ties are broken deterministically by legal-action order.","This is a hand-coded heuristic, not a gradient-trained policy. Probabilities inform scores; no forward search is used." ]},
"search":{"name":"Hidden-hand sampling + team minimax search (alpha-beta)","steps":["1. Reconstruct the unseen card pool from the acting player's observation; sample possible hidden hands using hand counts and known-card history. The agent never reads actual opponents' hands.","2. For each sampled world, search every legal root action. Each depth unit is one real decision node. The acting team maximizes its score; the opposing team minimizes it.","3. Alpha-beta pruning skips branches that cannot change the current minimax result.","4. At the depth limit or a terminal state, evaluate the leaf using the selected function: HP only, HP plus material, or tactical factors.","5. Average each root action's leaf value across sampled worlds and play the action with the highest mean.","This is sampled-world full-width minimax with alpha-beta, not MCTS. Search uses only observation-compatible sampled states." ]},
"rollout":{"name":"Belief sampling + random complete-game rollouts", "steps":["1. Sample possible hidden hands using only the current player's observation.","2. Try each legal root action in each sampled world.","3. After that root action, every seat repeatedly chooses uniformly at random from legal actions until game end or a safety limit.","4. Average terminal team score (win=1, draw=0.5, loss=0) for each candidate; choose the highest mean.","The continuation policy is random. There is no heuristic policy, tree reuse, or UCT selection; this is not MCTS." ]},
"random":{"name":"Uniform random legal-action baseline","steps":["1. Ask the rules engine for all legal actions.","2. Select one legal action uniformly at random. No hidden-card inference, action scoring, or future search is used.","3. The rules engine applies all effects, range limits, responses, and victory conditions."]}}

ALGO['fixed']={'name':'Fixed-priority rule baseline (no inference)',
 'steps':['1. Read own hand, public HP, equipment and legal actions.',
          '2. Always rescue and defend when possible; use a fixed card ranking for discards and public drafts.',
          '3. Follow fixed priorities for healing, drawing, equipment, disruption and attacks.',
          '4. Avoid group damage to a critically wounded teammate. No hidden-card probability, search or training.']}
ALGO['structured']={'name':'Structured probability + fixed rule (structure_111, v0.3)',
 'steps':['1. Sample joint physical-card worlds consistent with visible cards, known history, and deductive negative evidence.',
          '2. Score Kills, Duels, AOEs, and delayed tactics over the joint samples including rescue & hand-overflow opportunity cost.',
          '3. Fall back to fixed-rule handling for non-tactical prep, responses, and discards.']}
ALGO['ismcts']={'name':'Rule-guided Information Set MCTS (ISMCTS)',
 'steps':['1. Redeterminize hidden worlds from legal observation at every simulation.',
          '2. Traverse the root-observer tree using availability-weighted UCT with observation-only root priors.',
          '3. Complete each simulated rollout using a fast rule continuation and evaluate truncated leaves.',
          '4. Select the root action with the highest visit count (robust child).']}
ALGO['enhanced_ismcts']={'name':'Enhanced ISMCTS (deductive beliefs + fast FixedRule rollout + judgment leaf)',
 'steps':['1. Extract exact deductive negative evidence (no-dodge, no-kill, unrescued ally death, auto-skipped play) from visible logs.',
          '2. Sample constraint-consistent physical worlds and run availability-UCT with prior-ordered expansion.',
          '3. Roll out tails using fast FixedRule continuation and evaluate truncated states with judgment-area awareness.',
          '4. Select the most visited root action (robust child).']}

def spec(cfg):
 d=dict(ALGO[cfg['kind']])
 if cfg['kind']=='heuristic':d['settings']=[{'deck_prior':'Belief: deck composition + hidden hand sizes','state_only':'Belief: visible card depletion + hidden hand sizes','history_plus_state':'Belief: visible depletion + known cards from visible history'}[cfg['inference']], 'Default hand-coded heuristic weights']
 elif cfg['kind']=='search':d['settings']=[f"Depth: {cfg['depth']} decision nodes",f"Sampled worlds per decision: {cfg['samples']}",f"Leaf evaluator: { {'hp_only':'HP only','material':'HP + cards/equipment','tactical':'HP + material + tactical factors','material_judgment':'HP + cards/equipment + judgment area','material_type':'HP + distinct card kinds (legacy)','tactical_type':'Tactical + distinct card kinds (legacy)','material_judgment_type':'Material + judgment, distinct kinds','tactical_judgment_type':'Tactical + judgment, distinct kinds'}[cfg['evaluator']] }"]
 elif cfg['kind']=='rollout':d['settings']=[f"Sampled worlds / random continuations: {cfg['samples']} per root action"]
 elif cfg['kind']=='structured':d['settings']=[f"Joint physical samples: {cfg['samples']}","Deductive negative evidence: enabled"]
 elif cfg['kind'] in ('ismcts','enhanced_ismcts'):d['settings']=[f"Step budget: {cfg.get('budget',1024)} engine decisions",f"Leaf evaluator: {cfg['evaluator']}"]
 return d

def make_agent(c,seed):
 if c['kind']=='fixed':return FixedRuleAgent()
 if c['kind']=='heuristic':return HeuristicAgent(inference_mode=c['inference'])
 if c['kind']=='structured':return StructuredProbabilityFixedAgent(StructuralParams(True,True,False,True),samples=max(8,c['samples']),seed=seed,deductive=True)
 if c['kind']=='search':return BeliefSearchAgent(depth=c['depth'],samples=c['samples'],seed=seed,evaluator=c['evaluator'])
 if c['kind']=='ismcts':return RuleGuidedInformationSetMCTSAgent(budget=c.get('budget',1024),horizon=64,seed=seed,evaluator=c['evaluator'],root_prior_strength=1.0)
 if c['kind']=='enhanced_ismcts':return EnhancedInformationSetMCTSAgent(budget=c.get('budget',1024),horizon=24,seed=seed,evaluator='material_judgment' if c['evaluator']=='material' else c['evaluator'],root_prior_strength=1.0,deductive=True)
 if c['kind']=='rollout':return BeliefRolloutAgent(samples=c['samples'],seed=seed,decision_cap=3000)
 return None

def default_config(kind='heuristic'):return {'kind':kind,'inference':'history_plus_state','depth':2,'samples':4,'evaluator':'material'}
STATE={'game':None,'seed':None,'configs':None,'agents':None,'events':[],'last_decision':None}
LOCK=threading.RLock()

def action_text(a):
 if a is None:return '-'
 text=KIND.get(a['type'],a['type'])
 if 'target' in a:text+=f" -> Seat {a['target']+1}"
 if a.get('choice'):text+=f" ({CARD.get(a['choice'],a['choice'])})"
 if a.get('cards'):text+=' ('+', '.join(CARD.get(x,x) for x in a['cards'])+')'
 if a.get('slot'):text+=f" ({a['slot'].replace('_',' ').title()})"
 return text

def add_event(e):STATE['events'].append(e);STATE['events']=STATE['events'][-300:]

def start_game(payload):
 seed=int(payload.get('seed',random.randrange(1,2**31)))
 cfgs={'0':dict(payload.get('team0') or default_config('heuristic')),'1':dict(payload.get('team1') or default_config('search'))}
 for cfg in cfgs.values():
  if cfg['kind'] not in ALGO:raise ValueError('Unknown agent type')
  cfg['depth']=max(1,min(4,int(cfg.get('depth',2))));cfg['samples']=max(1,min(32,int(cfg.get('samples',4))));cfg['budget']=max(64,min(4096,int(cfg.get('budget',1024))))
  if cfg['kind']=='heuristic' and cfg.get('inference') not in ('deck_prior','state_only','history_plus_state'):raise ValueError('Unknown inference mode')
  if cfg['kind'] in ('search','ismcts','enhanced_ismcts') and cfg.get('evaluator') not in ('hp_only','material','tactical','material_judgment','material_type','tactical_type','material_judgment_type','tactical_judgment_type'):raise ValueError('Unknown leaf evaluator')
 agents={t:make_agent(c,seed+int(t)*1009) for t,c in cfgs.items()}
 ruleset=payload.get('ruleset','v0.2')
 STATE.update(game=Game(seed,ruleset=ruleset),seed=seed,configs=cfgs,agents=agents,events=[],last_decision=None)
 add_event({'text':f'New game started (seed {seed})','kind':'system'})

def resolution_text(e):
 kind=e['kind']
 if kind=='judgment':
  outcome='hit' if e.get('hit') else 'passed' if e.get('passed') else 'failed'
  c=e.get('judgment_card_info',{});return f"Seat {e['seat']+1}: {CARD.get(e['delayed_card'],e['delayed_card'])} judgment = {c.get('suit')} {c.get('rank')} ({outcome})"
 if kind=='delay_place':return f"Seat {e['source']+1} places {CARD.get(e['card'],e['card'])} on seat {e['target']+1}"
 if kind=='lightning_move':return f"Lightning moves from seat {e['source']+1} to seat {e['target']+1}"
 if kind=='draw_skipped':return f"Seat {e['seat']+1} skips drawing due to Supply Shortage"
 seat=e.get('seat',e.get('target',e.get('victim',0)))+1
 if kind=='damage':return f"Seat {seat} takes {e['amount']} damage (HP {e['hp']})"
 if kind=='rescue':return f"Seat {e['rescuer']+1} rescues seat {e['victim']+1}"
 if kind=='grace_reveal':return 'Public draft: '+', '.join(CARD.get(c,c) for c in e['cards'])
 if kind=='grace_pick':return f"Seat {seat} takes {CARD.get(e['card'],e['card'])}"
 if kind=='heal':return f"Seat {seat} heals to {e['hp']} HP"
 if kind=='death':return f"Seat {seat} dies"
 if kind=='response':return f"Seat {seat} responds with {CARD.get(e['card'],e['card'])}"
 return f"Seat {seat}: no {'Kill' if kind=='no_response_kill' else 'Dodge'}"


def decision_details(game,seat,cfg,agent,action):
 obs=game.observe(seat);d={'action':action_text(action),'legal_actions':len(obs['legal_actions'])}
 if cfg['kind']=='heuristic':
  beliefs=observe_beliefs(obs,agent.calibrator,agent.inference_mode)
  ranked=[{'action':action_text(a),'score':round(agent.score_action(obs,a,beliefs),3),'chosen':a==action} for a in obs['legal_actions']]
  d['ranked_actions']=sorted(ranked,key=lambda x:(-x['score'],x['action']))[:12]
  d['beliefs']=[{'seat':s+1,'cards':{CARD.get(c,c):round(p,3) for c,p in probs.items()}} for s,probs in beliefs.items()]
 elif cfg['kind']=='search':
  diag=agent.diagnostics();d['ranked_actions']=[{'action':action_text(x['action']),'score':round(x['value'],3),'chosen':x['action']==action} for x in sorted(diag['scores'],key=lambda x:-x['value'])[:12]]
  st=diag['stats'];d['stats']={'Nodes':st['nodes'],'Sampled worlds':st['worlds'],'Pruned branches':st['cutoffs'],'Seconds':round(st['elapsed_seconds'],3)}
 elif cfg['kind'] in ('ismcts','enhanced_ismcts'):
  diag=agent.diagnostics();d['ranked_actions']=[{'action':action_text(x['action']),'score':round(x['value'] if x['value'] is not None else 0.,3),'chosen':x['action']==action} for x in sorted(diag['scores'],key=lambda x:-(x['visits'] or 0))[:12]]
  st=diag['stats'];d['stats']={'Simulations':st['simulations'],'Engine steps':st['engine_steps'],'Tree nodes':st['tree_nodes'],'Seconds':round(st['elapsed_seconds'],3)}
 elif cfg['kind']=='rollout':d['note']='Rollout baseline currently exposes the selected action, but not per-candidate rollout diagnostics.'
 return d

def step_game():
 g=STATE['game']
 if g is None:start_game({});g=STATE['game']
 if g.terminal:return
 seat=g.current;team=str(g.players[seat]['team']);cfg=STATE['configs'][team];agent=STATE['agents'][team];obs=g.observe(seat)
 if cfg['kind']=='random':action=g.policy_rng.choice(obs['legal_actions'])
 elif cfg['kind']=='rollout':action=agent.choose_action(g,seat)
 else:action=agent.choose_action(obs)
 details=decision_details(g,seat,cfg,agent,action);phase=g.phase;log_start=len(g.log);g.step(action)
 details['resolution_events']=[resolution_text(e) for e in g.log[log_start:] if e.get('visible_to') is None and e['kind'] in ('damage','rescue','death','heal','grace_reveal','grace_pick','response','no_response_kill','no_dodge','judgment','delay_place','lightning_move','draw_skipped')]
 text=f"Seat {seat+1} ({'Red' if team=='0' else 'Blue'} team, {PHASE.get(phase,phase)}): {action_text(action)}"
 event={'text':text,'kind':'action','seat':seat,'details':details};add_event(event);STATE['last_decision']=event
 if g.terminal:add_event({'text':'Draw' if g.winner is None else ('Red' if g.winner==0 else 'Blue')+' team wins','kind':'result'})

def snapshot():
 g=STATE['game']
 if g is None:start_game({});g=STATE['game']
 current=None if g.terminal else g.current;players=[]
 for p in g.players:
  players.append({'seat':p['seat'],'team':p['team'],'hp':p['hp'],'alive':p['alive'],'hand':[CARD.get(str(c),str(c)) for c in p['hand']],'hand_details':[{'kind':CARD.get(str(c),str(c)),'suit':getattr(c,'suit',None),'rank':getattr(c,'rank',None),'card_id':getattr(c,'card_id',None)} for c in p['hand']],'equipment':{k:(CARD.get(str(v),str(v)) if v else None) for k,v in p['equipment'].items()},'judgment_area':[{'kind':CARD.get(str(c),str(c)),'suit':getattr(c,'suit',None),'rank':getattr(c,'rank',None),'card_id':getattr(c,'card_id',None)} for c in p.get('judgment_area',[])],'current':p['seat']==current})
 teams={t:{'spec':spec(STATE['configs'][str(t)]),'config':STATE['configs'][str(t)]} for t in (0,1)}
 return {'ruleset':g.ruleset,'card_total':sum(g.card_counts.values()),'public_pool':[CARD.get(str(c),str(c)) for c in getattr(g,'public_pool',[])],'resolving':[CARD.get(str(c),str(c)) for c in g.resolving],'effect':getattr(g,'effect',None),'seed':STATE['seed'],'turn':g.turn_count,'phase':PHASE.get(g.phase,g.phase),'current':current,'terminal':g.terminal,'winner':g.winner,'players':players,'deck_count':len(g.deck),'discard':[CARD.get(str(c),str(c)) for c in g.discard_pile],'teams':teams,'events':STATE['events'],'last_decision':STATE['last_decision'],'spectator_note':'Spectator mode reveals all hands for human observation. Agents still receive only their own hand and public information.'}

class Handler(BaseHTTPRequestHandler):
 def log_message(self,*args):pass
 def send(self,code,body,ctype='application/json; charset=utf-8'):
  data=body if isinstance(body,bytes) else body.encode('utf-8');self.send_response(code);self.send_header('Content-Type',ctype);self.send_header('Content-Length',str(len(data)));self.send_header('Cache-Control','no-store');self.end_headers();self.wfile.write(data)
 def do_GET(self):
  path=urlparse(self.path).path
  if path=='/':return self.send(200,(ROOT/'index.html').read_bytes(),'text/html; charset=utf-8')
  if path=='/api/state':
   with LOCK:return self.send(200,json.dumps(snapshot(),ensure_ascii=True))
  return self.send(404,'Not found','text/plain; charset=utf-8')
 def do_POST(self):
  try:
   size=int(self.headers.get('Content-Length',0));payload=json.loads(self.rfile.read(size) or b'{}')
   with LOCK:
    if self.path=='/api/new':start_game(payload)
    elif self.path=='/api/step':step_game()
    else:return self.send(404,'Not found','text/plain; charset=utf-8')
    return self.send(200,json.dumps(snapshot(),ensure_ascii=True))
  except Exception as exc:return self.send(400,json.dumps({'error':str(exc)}),'application/json; charset=utf-8')
class Server(ThreadingHTTPServer):daemon_threads=True
def main():
 server=Server(('127.0.0.1',8765),Handler);print('2v2 Sanguosha spectator UI: http://127.0.0.1:8765/',flush=True)
 try:server.serve_forever()
 except KeyboardInterrupt:pass
 finally:server.server_close()
if __name__=='__main__':main()
