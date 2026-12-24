"""Tune the direct value of calibrated all-card threat estimates on held-out opponents."""
import argparse,json
from pathlib import Path
from dataclasses import replace
from sgs2v2.agents.probability.agent import AgentParams
from experiments.evaluation.agent_benchmark import evaluate


def main():
 ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--games-per-side',type=int,default=30);ap.add_argument('--seed',type=int,default=62000)
 ap.add_argument('--calibrator',type=Path,required=True);ap.add_argument('--out',type=Path,required=True);a=ap.parse_args()
 model=json.loads(a.calibrator.read_text(encoding='utf-8'));profiles=('balanced','aggressive','defensive')
 results=[]
 for bonus in (0.0,1.0,3.0,6.0,10.0):
  params=replace(AgentParams(),threat_target_bonus=bonus)
  by={o:evaluate(params,o,a.games_per_side,a.seed,model) for o in profiles}
  score=sum(r['score_rate'] for r in by.values())/len(by)
  margin=sum(r['average_terminal_hp_margin'] for r in by.values())/len(by)
  item={'threat_target_bonus':bonus,'score_rate_mean':score,'hp_margin_mean':margin,'opponents':by}
  results.append(item);print(f"bonus={bonus:.2f} balanced_score={score:.4f} margin={margin:.3f}",flush=True)
 results.sort(key=lambda x:(x['score_rate_mean'],x['hp_margin_mean']),reverse=True)
 report={'seed_start':a.seed,'games_per_side_per_opponent':a.games_per_side,'opponents':list(profiles),
         'ranking':[{'threat_target_bonus':r['threat_target_bonus'],'score_rate_mean':r['score_rate_mean'],'hp_margin_mean':r['hp_margin_mean']} for r in results],
         'results':results}
 a.out.parent.mkdir(parents=True,exist_ok=True);a.out.write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
 print('top',report['ranking'][0],flush=True)
if __name__=='__main__':main()
