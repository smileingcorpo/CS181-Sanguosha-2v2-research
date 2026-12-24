"""Held-out paired matchup comparison of selected parameters vs baseline."""
from __future__ import annotations
import argparse,json,random
from pathlib import Path
from dataclasses import asdict
from experiments.evaluation.agent_benchmark import OPPONENT_PROFILES,_play
from sgs2v2.agents.probability.agent import AgentParams


def ci(values,seed):
 rng=random.Random(seed);boot=[]
 for _ in range(5000):boot.append(sum(rng.choice(values) for _ in values)/len(values))
 boot.sort();return [boot[int(.025*len(boot))],boot[min(len(boot)-1,int(.975*len(boot)))]]

def main():
 ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--train-report',type=Path,required=True);ap.add_argument('--calibrator',type=Path,required=True)
 ap.add_argument('--games-per-side',type=int,default=100);ap.add_argument('--seed',type=int,default=90000);ap.add_argument('--out',type=Path,required=True);ap.add_argument('--candidate-name',default='mixed_fast');a=ap.parse_args()
 train=json.loads(a.train_report.read_text(encoding='utf-8'));model=json.loads(a.calibrator.read_text(encoding='utf-8'))
 selected=next(r for r in train['ranking'] if r['name']==a.candidate_name)['parameters']
 candidate_key=a.candidate_name;params={'baseline':AgentParams(), candidate_key:AgentParams(**selected)};profiles=('weak','balanced','aggressive','defensive')
 report={'evaluation':'held_out_paired_parameter_validation','seed_start':a.seed,'games_per_side':a.games_per_side,
         'calibrator':str(a.calibrator),'agents':{}}
 for name,param in params.items():report['agents'][name]={}
 for opponent in profiles:
  paired=[]
  for i in range(a.games_per_side):
   deltas=[]
   for team in (0,1):
    sa,_,_,_=_play(a.seed+i,team,params[candidate_key],opponent,model)
    sb,_,_,_=_play(a.seed+i,team,params['baseline'],opponent,model)
    deltas.append(sa-sb)
    for agent_name,score in ((candidate_key,sa),('baseline',sb)):
     by=report['agents'][agent_name].setdefault(opponent,{'scores':[]})
     by['scores'].append(score)
   paired.append(sum(deltas)/len(deltas))
  for agent_name in params:
   vals=report['agents'][agent_name][opponent].pop('scores')
   report['agents'][agent_name][opponent]={'games':len(vals),'score_rate':sum(vals)/len(vals),
                                           'wins':sum(x==1 for x in vals),'draw_half_points':sum(x==.5 for x in vals)}
  report.setdefault('paired_deltas',{})[opponent]={f'{candidate_key}_minus_baseline_score_rate':sum(paired)/len(paired),
      'seed_block_95_ci':ci(paired,a.seed+len(opponent))}
  print(opponent,report['agents'][candidate_key][opponent]['score_rate'],
        report['agents']['baseline'][opponent]['score_rate'],report['paired_deltas'][opponent],flush=True)
 report['parameters']={k:asdict(v) for k,v in params.items()}
 a.out.parent.mkdir(parents=True,exist_ok=True);a.out.write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
 print('saved',a.out)
if __name__=='__main__':main()
