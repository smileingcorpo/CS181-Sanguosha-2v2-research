"""Evaluate calibration with episode-grouped k-fold cross-validation.

Fits Platt calibration on training games and evaluates on held-out games.
Audit labels are used only for offline fitting/evaluation, never as policy inputs.
"""
from __future__ import annotations
import argparse
import json
import math
import random
from collections import defaultdict
from pathlib import Path


def fit_platt(rows: list[tuple[float, int]], iterations: int = 100) -> tuple[float, float]:
    """Newton fit for logistic calibration using (predicted_probability, label)."""
    a, b = 1.0, 0.0
    eps = 1e-6
    for _ in range(iterations):
        g0 = g1 = h00 = h01 = h11 = 0.0
        for probability, label in rows:
            p = min(1.0 - eps, max(eps, probability))
            x = math.log(p / (1.0 - p))
            z = max(-30.0, min(30.0, a * x + b))
            q = 1.0 / (1.0 + math.exp(-z))
            residual = label - q
            weight = q * (1.0 - q)
            g0 += residual * x
            g1 += residual
            h00 += weight * x * x
            h01 += weight * x
            h11 += weight
        det = h00 * h11 - h01 * h01
        if det < 1e-12:
            break
        da = (h11 * g0 - h01 * g1) / det
        db = (-h01 * g0 + h00 * g1) / det
        # Damping keeps the Newton iteration stable on small/separable subsets.
        scale = min(1.0, 2.0 / max(abs(da), abs(db), 1e-12))
        a += scale * da
        b += scale * db
        if max(abs(scale * da), abs(scale * db)) < 1e-7:
            break
    return a, b


def apply_platt(probability: float, params: tuple[float, float]) -> float:
    a, b = params
    p = min(1.0 - 1e-6, max(1e-6, probability))
    x = math.log(p / (1.0 - p))
    z = max(-30.0, min(30.0, a * x + b))
    return 1.0 / (1.0 + math.exp(-z))


def metrics(rows: list[tuple[float, int]]) -> dict[str, float]:
    n = len(rows)
    eps = 1e-12
    return {
        "n": n,
        "mean_prediction": sum(p for p, _ in rows) / n,
        "observed_rate": sum(y for _, y in rows) / n,
        "brier": sum((p-y)**2 for p, y in rows) / n,
        "log_loss": -sum(y*math.log(max(eps,p)) + (1-y)*math.log(max(eps,1-p)) for p,y in rows) / n,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--policy", type=Path, required=True)
    ap.add_argument("--audit", type=Path, required=True)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--split-seed", type=int, default=2026)
    ap.add_argument("--bootstrap-samples", type=int, default=5000)
    ap.add_argument("--report-out", type=Path, help="Optional path for saving the JSON report.")
    args = ap.parse_args()

    labels = {}
    for line in args.audit.open(encoding="utf-8"):
        item = json.loads(line)
        labels[item["sample_id"]] = {x["seat"]: x for x in item["hidden_opponent_hands"]}

    games = set()
    rows = {"dodge": [], "peach": []}
    policy_rows = 0
    for line in args.policy.open(encoding="utf-8"):
        item = json.loads(line)
        policy_rows += 1
        games.add(item["episode_id"])
        if item["sample_id"] not in labels:
            raise ValueError(f"Missing audit label for {item['sample_id']}")
        truth = labels[item["sample_id"]]
        for opponent in item["opponent_beliefs"]:
            if opponent["seat"] not in truth:
                raise ValueError(f"Missing opponent truth for {item['sample_id']} seat {opponent['seat']}")
            actual = truth[opponent["seat"]]
            for card in rows:
                rows[card].append((item["episode_id"], opponent["belief"][card], int(actual[f"has_{card}"])) )

    if not 2 <= args.folds <= len(games):
        raise SystemExit(f"--folds must be between 2 and {len(games)}")
    rng = random.Random(args.split_seed)
    shuffled_games = sorted(games)
    rng.shuffle(shuffled_games)
    fold_games = [set(shuffled_games[i::args.folds]) for i in range(args.folds)]
    output = {
        "evaluation": "episode_grouped_k_fold_cross_validation",
        "games_total": len(games),
        "policy_decision_rows": policy_rows,
        "folds": args.folds,
        "split_seed": args.split_seed,
        "audit_used_for": "offline calibration fitting/evaluation only; never policy observation",
        "cards": {},
    }

    for card, samples in rows.items():
        oof_raw = []
        oof_calibrated = []
        oof_baseline = []
        per_game = defaultdict(lambda: {"raw": [], "calibrated": [], "baseline": []})
        fold_reports = []
        params_by_fold = []
        for fold_index, test_games in enumerate(fold_games):
            train = [(p, y) for ep, p, y in samples if ep not in test_games]
            test = [(ep, p, y) for ep, p, y in samples if ep in test_games]
            params = fit_platt([(p, y) for p, y in train])
            train_rate = sum(y for _, y in train) / len(train)
            fold_raw = [(p, y) for _, p, y in test]
            fold_cal = [(apply_platt(p, params), y) for _, p, y in test]
            fold_base = [(train_rate, y) for _, _, y in test]
            fold_reports.append({
                "fold": fold_index,
                "train_games": len(games - test_games),
                "test_games": len(test_games),
                "platt_parameters_logit_scale_and_bias": [params[0], params[1]],
                "raw": metrics(fold_raw),
                "calibrated": metrics(fold_cal),
                "train_prevalence_baseline": metrics(fold_base),
            })
            params_by_fold.append([params[0], params[1]])
            for (ep, p, y), cp, bp in zip(test, fold_cal, fold_base):
                oof_raw.append((p, y))
                oof_calibrated.append(cp)
                oof_baseline.append(bp)
                per_game[ep]["raw"].append((p, y))
                per_game[ep]["calibrated"].append(cp)
                per_game[ep]["baseline"].append(bp)

        # Bootstrap whole games, not correlated within-game decision samples.
        game_ids = sorted(per_game)
        rng_boot = random.Random(args.split_seed + (0 if card == "dodge" else 1))
        boot_deltas = {"calibrated_minus_raw": [], "calibrated_minus_baseline": []}
        per_game_delta = {}
        for ep, g in per_game.items():
            m_raw = metrics(g["raw"])["brier"]
            m_cal = metrics(g["calibrated"])["brier"]
            m_base = metrics(g["baseline"])["brier"]
            per_game_delta[ep] = (m_cal - m_raw, m_cal - m_base)
        for _ in range(args.bootstrap_samples):
            chosen = [rng_boot.choice(game_ids) for _ in game_ids]
            boot_deltas["calibrated_minus_raw"].append(
                sum(per_game_delta[ep][0] for ep in chosen) / len(chosen))
            boot_deltas["calibrated_minus_baseline"].append(
                sum(per_game_delta[ep][1] for ep in chosen) / len(chosen))
        for values in boot_deltas.values():
            values.sort()
        boot_ci = {
            name: {
                "mean_episode_brier_delta": sum(values) / len(values),
                "game_bootstrap_95_percent_interval": [values[int(0.025 * len(values))], values[min(len(values)-1, int(0.975 * len(values)))]]
            }
            for name, values in boot_deltas.items()
        }

        bins = defaultdict(lambda: [0, 0.0, 0])
        for p, y in oof_calibrated:
            bucket = min(9, int(p * 10))
            bins[bucket][0] += 1
            bins[bucket][1] += p
            bins[bucket][2] += y
        output["cards"][card] = {
            "samples": len(oof_raw),
            "out_of_fold_raw": metrics(oof_raw),
            "out_of_fold_calibrated": metrics(oof_calibrated),
            "out_of_fold_train_prevalence_baseline": metrics(oof_baseline),
            "paired_game_bootstrap_brier_deltas": boot_ci,
            "folds_detail": fold_reports,
            "calibrated_out_of_fold_bins": [
                {"range": f"{b/10:.1f}-{(b+1)/10:.1f}", "count": v[0],
                 "mean_prediction": v[1]/v[0], "observed_rate": v[2]/v[0]}
                for b, v in sorted(bins.items())
            ],
        }
    rendered = json.dumps(output, ensure_ascii=False, indent=2)
    if args.report_out:
        args.report_out.parent.mkdir(parents=True, exist_ok=True)
        args.report_out.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)


if __name__ == "__main__":
    main()
