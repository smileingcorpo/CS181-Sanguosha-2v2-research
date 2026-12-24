"""Fit the v2 deployable calibrator on v3 known-card-conditioned data."""
import argparse,json
from collections import defaultdict
from pathlib import Path
from experiments.calibration.evaluate_probability_calibration import fit_platt


def main():
 ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--policy',type=Path,required=True);ap.add_argument('--audit',type=Path,required=True);ap.add_argument('--out',type=Path,required=True);a=ap.parse_args()
 truth={}
 for line in a.audit.open(encoding='utf-8'):
  r=json.loads(line);truth[r['sample_id']]={x['seat']:x for x in r['hidden_opponent_hands']}
 rows=defaultdict(list);games=set();decisions=0
 for line in a.policy.open(encoding='utf-8'):
  r=json.loads(line);decisions+=1;games.add(r['episode_id']);labels=truth[r['sample_id']]
  for opp in r['opponent_beliefs']:
   for card in ('dodge','peach'):
    rows[card].append((opp['belief_known_cards'][card],int(labels[opp['seat']][f'has_{card}'])))
 cards={}
 for card,samples in rows.items():
  scale,bias=fit_platt(samples);cards[card]={'scale':scale,'bias':bias,'training_examples':len(samples)}
 model={'schema_version':2,'method':'Platt calibration over exact-known-card-conditioned hypergeometric belief','source_policy':str(a.policy),'source_audit':str(a.audit),'games':len(games),'policy_decision_rows':decisions,'warning':'Fitted using all source games; evaluate generalization only with grouped holdout/cross-validation. Audit labels are training-only and must never enter live observations.','cards':cards}
 a.out.parent.mkdir(parents=True,exist_ok=True);a.out.write_text(json.dumps(model,ensure_ascii=False,indent=2)+'\n',encoding='utf-8');print(json.dumps(model,ensure_ascii=False,indent=2))
if __name__=='__main__':main()
