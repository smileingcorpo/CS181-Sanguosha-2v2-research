"""Episode-grouped cross-validation for all card-presence beliefs (v2 known cards)."""
from __future__ import annotations
import argparse, json, random
from collections import defaultdict
from pathlib import Path
from experiments.calibration.evaluate_probability_calibration import fit_platt, apply_platt, metrics
from sgs2v2.inference.private_card_knowledge import condition_hypergeometric_belief
from sgs2v2.engine import CARD_COUNTS


def load_rows(policy_path: Path, audit_path: Path):
    labels = {}
    with audit_path.open(encoding="utf-8-sig") as f:
        for line in f:
            row=json.loads(line)
            labels[row["sample_id"]]={x["seat"]:x for x in row["hidden_opponent_hands"]}
    rows=defaultdict(list); games=set(); decisions=0
    with policy_path.open(encoding="utf-8-sig") as f:
        for line in f:
            row=json.loads(line); decisions+=1; ep=row["episode_id"]; games.add(ep)
            truth=labels[row["sample_id"]]
            known={int(s):c for s,c in row.get("known_cards_by_seat",{}).items()}
            sizes={int(x["seat"]):int(x["hand_count"]) for x in row["observation"]["players"]
                   if x["alive"] and x["seat"]!=row["viewer"]}
            for opp in row["opponent_beliefs"]:
                seat=int(opp["seat"]); actual=truth[seat]["hand"]
                for card in CARD_COUNTS:
                    p=condition_hypergeometric_belief(row["unseen_card_counts"],sizes,known,seat,card)
                    rows[card].append((ep,p,int(actual.get(card,0)>0)))
    return rows, games, decisions


def evaluate(policy: Path, audit: Path, folds_n: int=5, seed: int=20261201) -> dict:
    rows,games,decisions=load_rows(policy,audit)
    if folds_n<2 or folds_n>len(games): raise ValueError("invalid fold count")
    ids=sorted(games);random.Random(seed).shuffle(ids);folds=[set(ids[i::folds_n]) for i in range(folds_n)]
    report={"evaluation":"episode_grouped_k_fold_all_card_presence","games":len(games),"decision_rows":decisions,
            "opponent_samples":sum(len(v) for v in rows.values())//len(CARD_COUNTS),"folds":folds_n,"seed":seed,"cards":{}}
    for card,samples in rows.items():
        oof={"raw":[],"platt":[],"prevalence":[]}; fold_details=[]
        for fi,test_games in enumerate(folds):
            train=[(p,y) for ep,p,y in samples if ep not in test_games]
            test=[(ep,p,y) for ep,p,y in samples if ep in test_games]
            model=fit_platt([(p,y) for p,y in train]); prevalence=sum(y for _,y in train)/len(train)
            preds={"raw":[],"platt":[],"prevalence":[]}
            for _,p,y in test:
                preds["raw"].append((p,y));preds["platt"].append((apply_platt(p,model),y));preds["prevalence"].append((prevalence,y))
            for key in oof:oof[key].extend(preds[key])
            fold_details.append({"fold":fi,"train_samples":len(train),"test_samples":len(test),
                                 "metrics":{k:metrics(v) for k,v in preds.items()},
                                 "platt_scale":model[0],"platt_bias":model[1]})
        report["cards"][card]={"samples":len(samples),"positive_rate":sum(y for _,_,y in samples)/len(samples),
                                "out_of_fold_metrics":{k:metrics(v) for k,v in oof.items()},"fold_details":fold_details}
    return report


def fit_full(policy: Path,audit: Path) -> dict:
    rows,games,decisions=load_rows(policy,audit);cards={}
    for card,samples in rows.items():
        scale,bias=fit_platt([(p,y) for _,p,y in samples])
        cards[card]={"scale":scale,"bias":bias,"training_examples":len(samples)}
    return {"schema_version":2,"method":"Platt calibrated all-card exact-known-card hypergeometric beliefs",
            "source_games":len(games),"policy_decision_rows":decisions,"cards":cards,
            "warning":"For deployment only after validation on new games; audit labels must never enter acting observations."}


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument("--policy",type=Path,required=True);ap.add_argument("--audit",type=Path,required=True)
    ap.add_argument("--report-out",type=Path,required=True);ap.add_argument("--model-out",type=Path,required=True)
    ap.add_argument("--folds",type=int,default=5);ap.add_argument("--seed",type=int,default=20261201);a=ap.parse_args()
    report=evaluate(a.policy,a.audit,a.folds,a.seed);model=fit_full(a.policy,a.audit)
    for path,value in ((a.report_out,report),(a.model_out,model)):
        path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(value,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(json.dumps({"report":str(a.report_out),"model":str(a.model_out),"evaluation":{c:v["out_of_fold_metrics"] for c,v in report["cards"].items()}},ensure_ascii=False,indent=2))

if __name__=="__main__":main()

