"""Paired evaluation of all-card calibration as a decision-policy feature."""
import argparse,json,random
from pathlib import Path
from sgs2v2.agents.probability.agent import AgentParams
from experiments.evaluation.agent_benchmark import _play

def ci(vals,seed):
 r=random.Random(seed);s=sorted(sum(r.choice(vals) for _ in vals)/len(vals) for _ in range(5000))
 return [s[int(.025*len(s))],s[min(len(s)-1,int(.975*len(s)))]]
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--games-per-side',type=int,default=150);ap.add_argument('--seed',type=int,default=150000);ap.add_argument('--calibrator',type=Path,required=True);ap.add_argument('--out',type=Path,required=True);a=ap.parse_args()
 model=json.loads(a.calibrator.read_text(encoding='utf-8'));result={'seed_start':a.seed,'games_per_side':a.games_per_side,'opponents':{}}
 for opp in ('balanced','aggressive','defensive'):
  scores={'calibrated':[],'raw':[]};deltas=[]
  for i in range(a.games_per_side):
   ds=[]
   for team in (0,1):
    cal=_play(a.seed+i,team,AgentParams(),opp,model,model)[0]
    raw=_play(a.seed+i,team,AgentParams(),opp,None,model)[0]
    scores['calibrated'].append(cal);scores['raw'].append(raw);ds.append(cal-raw)
   deltas.append(sum(ds)/2)
  result['opponents'][opp]={'calibrated_score':sum(scores['calibrated'])/len(scores['calibrated']),
      'raw_score':sum(scores['raw'])/len(scores['raw']),'paired_calibrated_minus_raw':sum(deltas)/len(deltas),
      'seed_block_95_ci':ci(deltas,a.seed+len(opp))}
  print(opp,result['opponents'][opp],flush=True)
 a.out.parent.mkdir(parents=True,exist_ok=True);a.out.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
if __name__=='__main__':main()
