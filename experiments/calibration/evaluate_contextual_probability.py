"""Compare contextual probability calibration to v1 using episode-grouped CV.

Features are restricted to acting-player-visible counts already in policy JSONL.
Audit labels are used only offline as supervised labels.
"""
from __future__ import annotations
import argparse
import json
import math
import random
from collections import defaultdict
from pathlib import Path
from experiments.calibration.evaluate_probability_calibration import fit_platt, apply_platt, metrics


def solve_linear(a: list[list[float]], b: list[float]) -> list[float]:
    n = len(b)
    m = [row[:] + [rhs] for row, rhs in zip(a, b)]
    for col in range(n):
        pivot = max(range(col, n), key=lambda r: abs(m[r][col]))
        if abs(m[pivot][col]) < 1e-12:
            raise ArithmeticError("Singular calibration Hessian")
        m[col], m[pivot] = m[pivot], m[col]
        div = m[col][col]
        m[col] = [v / div for v in m[col]]
        for r in range(n):
            if r == col:
                continue
            factor = m[r][col]
            m[r] = [x - factor*y for x, y in zip(m[r], m[col])]
    return [m[i][-1] for i in range(n)]


def raw_features(row: dict, opponent: dict, card: str) -> list[float]:
    p = min(1 - 1e-6, max(1e-6, opponent["belief"][card]))
    n = row["unseen_total"]
    k = row["unseen_card_counts"][card]
    return [math.log(p/(1-p)), float(opponent["hand_size"]), math.log(max(1,n)), k/n if n else 0.0]


def fit_context(rows: list[tuple[list[float], int]], l2: float = 0.01) -> tuple[list[float], list[float], list[float]]:
    width = len(rows[0][0])
    means = [sum(x[j] for x,_ in rows)/len(rows) for j in range(width)]
    scales = []
    for j in range(width):
        variance = sum((x[j]-means[j])**2 for x,_ in rows)/len(rows)
        scales.append(math.sqrt(variance) if variance > 1e-12 else 1.0)
    xs = [[1.0] + [(x[j]-means[j])/scales[j] for j in range(width)] for x,_ in rows]
    ys = [y for _,y in rows]
    dim = width + 1
    beta = [0.0]*dim
    beta[1] = 1.0
    for _ in range(80):
        grad = [0.0]*dim
        hess = [[0.0]*dim for _ in range(dim)]
        for x,y in zip(xs,ys):
            z = max(-30.0,min(30.0,sum(b*v for b,v in zip(beta,x))))
            q = 1/(1+math.exp(-z))
            w = q*(1-q)
            for i in range(dim):
                grad[i] += x[i]*(q-y)/len(xs)
                for j in range(dim):
                    hess[i][j] += x[i]*x[j]*w/len(xs)
        for j in range(1,dim):
            grad[j] += l2*beta[j]
            hess[j][j] += l2
        try:
            delta = solve_linear(hess, grad)
        except ArithmeticError:
            break
        beta = [b-d for b,d in zip(beta,delta)]
        if max(abs(d) for d in delta) < 1e-7:
            break
    return beta, means, scales


def predict_context(features: list[float], model: tuple[list[float],list[float],list[float]]) -> float:
    beta, means, scales = model
    xs = [1.0] + [(x-means[i])/scales[i] for i,x in enumerate(features)]
    z = max(-30.0,min(30.0,sum(b*x for b,x in zip(beta,xs))))
    return 1/(1+math.exp(-z))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--policy", type=Path, required=True)
    ap.add_argument("--audit", type=Path, required=True)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--bootstrap-samples", type=int, default=3000)
    ap.add_argument("--report-out", type=Path, required=True)
    args = ap.parse_args()
    truth_by_id = {}
    for line in args.audit.open(encoding="utf-8"):
        r=json.loads(line); truth_by_id[r["sample_id"]]={x["seat"]:x for x in r["hidden_opponent_hands"]}
    games=set(); data={"dodge":[],"peach":[]}; decision_rows=0
    for line in args.policy.open(encoding="utf-8"):
        r=json.loads(line); decision_rows+=1; ep=r["episode_id"]; games.add(ep)
        truths=truth_by_id.get(r["sample_id"])
        if truths is None: raise ValueError(f"Missing audit sample {r['sample_id']}")
        for opp in r["opponent_beliefs"]:
            actual=truths[opp["seat"]]
            for card in data:
                data[card].append((ep,raw_features(r,opp,card),opp["belief"][card],int(actual[f"has_{card}"])))
    if args.folds<2 or args.folds>len(games): raise SystemExit("Invalid fold count")
    shuffled=sorted(games); random.Random(args.seed).shuffle(shuffled)
    folds=[set(shuffled[i::args.folds]) for i in range(args.folds)]
    report={"evaluation":"episode_grouped_k_fold_contextual_calibration","games":len(games),"decision_rows":decision_rows,"folds":args.folds,"seed":args.seed,"features":["base_probability_logit","opponent_hand_size","log_unseen_total","target_card_fraction_in_unseen_pool"],"l2":0.01,"cards":{}}
    for card, samples in data.items():
        oof={"raw":[],"platt":[],"contextual":[],"baseline":[]}; per_game=defaultdict(lambda:defaultdict(list)); details=[]
        for fi,test_games in enumerate(folds):
            train=[s for s in samples if s[0] not in test_games]
            test=[s for s in samples if s[0] in test_games]
            platt=fit_platt([(s[2],s[3]) for s in train])
            ctx=fit_context([(s[1],s[3]) for s in train])
            prevalence=sum(s[3] for s in train)/len(train)
            pred_fold={"raw":[],"platt":[],"contextual":[],"baseline":[]}
            for ep,x,p,y in test:
                vals={"raw":p,"platt":apply_platt(p,platt),"contextual":predict_context(x,ctx),"baseline":prevalence}
                for name,val in vals.items():
                    oof[name].append((val,y)); per_game[ep][name].append((val,y)); pred_fold[name].append((val,y))
            details.append({"fold":fi,"train_games":len(games-test_games),"test_games":len(test_games),"metrics":{k:metrics(v) for k,v in pred_fold.items()},"context_coefficients_standardized":[ctx[0][0],*ctx[0][1:]]})
        game_ids=sorted(per_game); deltas={"contextual_minus_platt":[],"contextual_minus_raw":[],"contextual_minus_baseline":[]}
        per_episode_delta={}
        for ep in game_ids:
            ms={k:metrics(per_game[ep][k])["brier"] for k in oof}
            per_episode_delta[ep]=(ms["contextual"]-ms["platt"],ms["contextual"]-ms["raw"],ms["contextual"]-ms["baseline"])
        rng=random.Random(args.seed+(0 if card=="dodge" else 1))
        for _ in range(args.bootstrap_samples):
            chosen=[rng.choice(game_ids) for _ in game_ids]
            for i,key in enumerate(deltas): deltas[key].append(sum(per_episode_delta[e][i] for e in chosen)/len(chosen))
        ci={}
        for key,vals in deltas.items():
            vals.sort(); ci[key]={"mean_episode_brier_delta":sum(vals)/len(vals),"game_bootstrap_95_percent_interval":[vals[int(.025*len(vals))],vals[min(len(vals)-1,int(.975*len(vals)))]]}
        report["cards"][card]={"out_of_fold_metrics":{k:metrics(v) for k,v in oof.items()},"paired_game_bootstrap_brier_deltas":ci,"fold_details":details}
    rendered=json.dumps(report,ensure_ascii=False,indent=2)
    args.report_out.parent.mkdir(parents=True,exist_ok=True);args.report_out.write_text(rendered+"\n",encoding="utf-8")
    print(rendered)

if __name__=="__main__":main()

