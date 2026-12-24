"""Evaluate a frozen card calibrator on separate policy-generated games."""
from __future__ import annotations
import argparse,json
from pathlib import Path
from collections import defaultdict
from experiments.calibration.evaluate_all_card_beliefs import load_rows
from experiments.calibration.evaluate_probability_calibration import apply_platt,metrics


def main():
 ap=argparse.ArgumentParser(description=__doc__);ap.add_argument("--policy",type=Path,required=True);ap.add_argument("--audit",type=Path,required=True)
 ap.add_argument("--model",type=Path,required=True);ap.add_argument("--out",type=Path,required=True);a=ap.parse_args()
 rows,games,decisions=load_rows(a.policy,a.audit);model=json.loads(a.model.read_text(encoding="utf-8"));cards={}
 for card,samples in rows.items():
  params=(model["cards"][card]["scale"],model["cards"][card]["bias"])
  raw=[(p,y) for _,p,y in samples];cal=[(apply_platt(p,params),y) for _,p,y in samples]
  cards[card]={"samples":len(samples),"raw":metrics(raw),"calibrated":metrics(cal),
               "brier_delta_calibrated_minus_raw":metrics(cal)["brier"]-metrics(raw)["brier"],
               "logloss_delta_calibrated_minus_raw":metrics(cal)["log_loss"]-metrics(raw)["log_loss"]}
 report={"evaluation":"frozen_calibrator_policy_shift_holdout","games":len(games),"decision_rows":decisions,
         "calibrator_training":"separate 500-game uniform-random-policy dataset","cards":cards}
 a.out.parent.mkdir(parents=True,exist_ok=True);a.out.write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
 print(json.dumps({"games":len(games),"decision_rows":decisions,"cards":cards},ensure_ascii=False,indent=2))

if __name__=="__main__":main()
