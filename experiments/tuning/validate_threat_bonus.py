import argparse,json,random
from dataclasses import replace,asdict
from pathlib import Path
from experiments.evaluation.agent_benchmark import _play
from sgs2v2.agents.probability.agent import AgentParams

def ci(values,seed):
 r=random.Random(seed);b=sorted(sum(r.choice(values) for _ in values)/len(values) for _ in range(3000))
 return [b[int(.025*len(b))],b[min(len(b)-1,int(.975*len(b)))]]
def main():
 p=argparse.ArgumentParser();p.add_argument('--games-per-side',type=int,default=100);p.add_argument('--seed',type=int,default=70000);p.add_argument('--calibrator',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--tuned-bonus',type=float,default=0.25);a=p.parse_args()
 model=json.loads(a.calibrator.read_text(encoding='utf-8'));tuned_name=f'tuned_{a.tuned_bonus:g}';configs={'no_threat_bonus':replace(AgentParams(),threat_target_bonus=0),tuned_name:replace(AgentParams(),threat_target_bonus=a.tuned_bonus)}
 result={'seed_start':a.seed,'games_per_side':a.games_per_side,'opponents':{},'parameters':{k:asdict(v) for k,v in configs.items()}}
 for opp in ('balanced','aggressive','defensive'):
  scores={k:[] for k in configs};delta=[]
  for i in range(a.games_per_side):
   block=[]
   for team in (0,1):
    v={k:_play(a.seed+i,team,params,opp,model)[0] for k,params in configs.items()}
    for k in configs:scores[k].append(v[k])
    block.append(v[tuned_name]-v['no_threat_bonus'])
   delta.append(sum(block)/2)
  result['opponents'][opp]={k:{'score_rate':sum(v)/len(v),'games':len(v)} for k,v in scores.items()}
  result['opponents'][opp]['paired_delta_tuned_minus_zero']={'mean':sum(delta)/len(delta),'seed_block_95_ci':ci(delta,a.seed+len(opp))}
  print(opp,result['opponents'][opp],flush=True)
 a.out.parent.mkdir(parents=True,exist_ok=True);a.out.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
if __name__=='__main__':main()
