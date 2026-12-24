"""Fit deployable Platt-calibration parameters from probability JSONL + audit JSONL."""
from __future__ import annotations
import argparse
import json
from collections import defaultdict
from pathlib import Path
from experiments.calibration.evaluate_probability_calibration import fit_platt


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--policy", type=Path, required=True)
    ap.add_argument("--audit", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    audit = {}
    for line in args.audit.open(encoding="utf-8"):
        row = json.loads(line)
        audit[row["sample_id"]] = {x["seat"]: x for x in row["hidden_opponent_hands"]}
    samples = defaultdict(list)
    matched = 0
    for line in args.policy.open(encoding="utf-8"):
        row = json.loads(line)
        truth = audit.get(row["sample_id"])
        if truth is None:
            raise ValueError(f"No audit label for sample {row['sample_id']}")
        matched += 1
        for opponent in row["opponent_beliefs"]:
            if opponent["seat"] not in truth:
                raise ValueError(f"No hidden-hand label for {row['sample_id']} seat {opponent['seat']}")
            for card in ("dodge", "peach"):
                samples[card].append((opponent["belief"][card], int(truth[opponent["seat"]][f"has_{card}"])))
    if not matched:
        raise ValueError("Policy dataset was empty")
    cards = {}
    for card, rows in samples.items():
        scale, bias = fit_platt(rows)
        cards[card] = {"scale": scale, "bias": bias, "training_examples": len(rows)}
    model = {
        "schema_version": 1,
        "method": "Platt calibration over hypergeometric belief",
        "source_policy": str(args.policy),
        "source_audit": str(args.audit),
        "policy_decision_rows": matched,
        "warning": "Fitted on the full source dataset; do not report its in-sample scores as evaluation. Use grouped cross-validation for evaluation.",
        "cards": cards,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(model, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(model, ensure_ascii=False, indent=2))

if __name__ == "__main__":
    main()
