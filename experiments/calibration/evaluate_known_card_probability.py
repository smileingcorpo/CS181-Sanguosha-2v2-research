"""Compare v1 and known-card-conditioned probabilities on grouped folds."""
from __future__ import annotations
import argparse,json,random
from collections import defaultdict
from pathlib import Path
from experiments.calibration.evaluate_probability_calibration import fit_platt,apply_platt,metrics


def main():
 ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--policy',type=Path,required=True);ap.add_argument('--audit',type=Path,required=True);ap.add_argument('--folds',type=int,default=5);ap.add_argument('--seed',type=int,default=2026);ap.add_argument('--bootstrap-samples',type=int,default=3000);ap.add_argument('--report-out',type=Path,required=True);a=ap.parse_args()
 labels={}
 for line in a.audit.open(encoding='utf-8'):
  r=json.loads(line);labels[r['sample_id']]={x['seat']:x for x in r['hidden_opponent_hands']}
 games=set();data={'dodge':[],'peach':[]};rows=0;known_samples=0
 for line in a.policy.open(encoding='utf-8'):
  r=json.loads(line);rows+=1;ep=r['episode_id'];games.add(ep);truth=labels[r['sample_id']]
  for opp in r['opponent_beliefs']:
   t=truth[opp['seat']]
   if r['known_cards_by_seat'].get(str(opp['seat'])): known_samples+=1
   for card in data:data[card].append((ep,opp['belief_v1'][card],opp['belief_known_cards'][card],int(t[f'has_{card}'])))
 if not 2<=a.folds<=len(games):raise SystemExit('Invalid number of folds')
 ids=sorted(games);random.Random(a.seed).shuffle(ids);folds=[set(ids[i::a.folds]) for i in range(a.folds)]
 report={'evaluation':'episode_grouped_k_fold_cv_known_card_conditioning','games':len(games),'decision_rows':rows,'folds':a.folds,'seed':a.seed,'opponent_samples_with_any_exact_known_card':known_samples,'cards':{}}
 for card,samples in data.items():
  oof={k:[] for k in ('v1_raw','v1_platt','known_raw','known_platt','baseline')};per_game=defaultdict(lambda:defaultdict(list));fold_details=[]
  for fi,test_games in enumerate(folds):
   train=[s for s in samples if s[0] not in test_games];test=[s for s in samples if s[0] in test_games]
   m1=fit_platt([(s[1],s[3]) for s in train]);m2=fit_platt([(s[2],s[3]) for s in train]);prev=sum(s[3] for s in train)/len(train)
   fp={k:[] for k in oof}
   for ep,p1,p2,y in test:
    vals={'v1_raw':p1,'v1_platt':apply_platt(p1,m1),'known_raw':p2,'known_platt':apply_platt(p2,m2),'baseline':prev}
    for k,v in vals.items():oof[k].append((v,y));per_game[ep][k].append((v,y));fp[k].append((v,y))
   fold_details.append({'fold':fi,'train_games':len(games-test_games),'test_games':len(test_games),'metrics':{k:metrics(v) for k,v in fp.items()}})
  game_ids=sorted(per_game);pairs=[('known_platt_minus_v1_platt','known_platt','v1_platt'),('known_raw_minus_v1_raw','known_raw','v1_raw'),('known_platt_minus_baseline','known_platt','baseline')];deltas={k:[] for k,_,_ in pairs};perep={}
  for ep in game_ids:
   ms={k:metrics(per_game[ep][k])['brier'] for k in oof};perep[ep]={key:ms[x]-ms[y] for key,x,y in pairs}
  rng=random.Random(a.seed+(0 if card=='dodge' else 1))
  for _ in range(a.bootstrap_samples):
   picked=[rng.choice(game_ids) for _ in game_ids]
   for key,_,_ in pairs:deltas[key].append(sum(perep[e][key] for e in picked)/len(picked))
  cis={}
  for key,vals in deltas.items():
   vals.sort();cis[key]={'mean_episode_brier_delta':sum(vals)/len(vals),'game_bootstrap_95_percent_interval':[vals[int(.025*len(vals))],vals[min(len(vals)-1,int(.975*len(vals)))]]}
  report['cards'][card]={'out_of_fold_metrics':{k:metrics(v) for k,v in oof.items()},'paired_game_bootstrap_brier_deltas':cis,'fold_details':fold_details}
 rendered=json.dumps(report,ensure_ascii=False,indent=2);a.report_out.parent.mkdir(parents=True,exist_ok=True);a.report_out.write_text(rendered+'\n',encoding='utf-8');print(rendered)
if __name__=='__main__':main()
