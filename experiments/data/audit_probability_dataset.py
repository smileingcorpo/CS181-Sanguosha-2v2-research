"""Audit policy/audit JSONL pair integrity and detect obvious leakage."""
from __future__ import annotations
import json
from pathlib import Path

FORBIDDEN_POLICY_KEYS = {"hidden_opponent_hands", "true_hands", "audit_label", "ground_truth"}


def audit_pair(policy_path: str | Path, audit_path: str | Path) -> dict:
    truth = {}
    with Path(audit_path).open(encoding="utf-8-sig") as f:
        for line_no, line in enumerate(f, 1):
            row = json.loads(line)
            sid = row.get("sample_id")
            if sid in truth:
                raise ValueError(f"duplicate audit sample_id at line {line_no}: {sid}")
            truth[sid] = row
    seen = set(); rows = 0; opponent_labels = 0; known_copies_checked = 0
    with Path(policy_path).open(encoding="utf-8-sig") as f:
        for line_no, line in enumerate(f, 1):
            row = json.loads(line); rows += 1
            sid = row.get("sample_id")
            if sid in seen:
                raise ValueError(f"duplicate policy sample_id at line {line_no}: {sid}")
            seen.add(sid)
            leaked = FORBIDDEN_POLICY_KEYS.intersection(row)
            if leaked:
                raise ValueError(f"audit-only key leaked into policy row {sid}: {sorted(leaked)}")
            if sid not in truth:
                raise ValueError(f"policy sample {sid} has no audit row")
            labels = {x["seat"]: x for x in truth[sid].get("hidden_opponent_hands", [])}
            for opponent in row.get("opponent_beliefs", []):
                seat = opponent["seat"]
                if seat not in labels:
                    raise ValueError(f"missing audit label for sample {sid}, seat {seat}")
                opponent_labels += 1
                for key, belief_key in (("dodge", "dodge"), ("peach", "peach")):
                    p = opponent.get("belief_known_cards", {}).get(belief_key)
                    if p is None or not 0 <= p <= 1:
                        raise ValueError(f"invalid {belief_key} probability for sample {sid}")
                    # Empirical calibration is evaluated separately; this checks hard facts only.
                    known_n = row.get("known_cards_by_seat", {}).get(str(seat), {}).get(key, 0)
                    if known_n:
                        known_copies_checked += known_n
                        if labels[seat].get(f"has_{key}") is not True:
                            raise ValueError(f"known {key} contradicted by audit at sample {sid}, seat {seat}")
    extra = set(truth) - seen
    if extra:
        raise ValueError(f"audit has {len(extra)} unmatched samples")
    return {"policy_rows": rows, "matched_audit_rows": len(truth),
            "opponent_labels_checked": opponent_labels,
            "known_card_copies_verified": known_copies_checked,
            "information_leakage_keys_found": 0, "status": "PASS"}


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--policy", required=True, type=Path)
    ap.add_argument("--audit", required=True, type=Path)
    ap.add_argument("--out", type=Path, help="optional JSON report path")
    args = ap.parse_args()
    rendered = json.dumps(audit_pair(args.policy, args.audit), ensure_ascii=False, indent=2)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)

if __name__ == "__main__": main()
