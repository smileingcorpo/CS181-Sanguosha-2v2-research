# Scoring Adjustment and Probability-Evidence Ablation (2026-12-08)

## Objective

The prior experiment found little matchup separation among three information levels (deck prior, current public state, and current state plus trackable history) when using the same heuristic scorer. This experiment adds one explicit scoring term to test whether richer hidden-hand beliefs affect action selection and match outcomes.

## Scoring change

For random-hand dismantle/steal actions, the existing score is:

`score = alpha * expected_hand_card_value + hand_disruption * (1 + max(0, 2 - target_hp) * 0.25) + steal_gain - played_card_value`

Here alpha is 0.85 for dismantle and 1.0 for steal; steal_gain is nonzero only for steal. The emphasized version adds:

`threat_excess = max(0, sum_c w_c * (P(target has c | evidence) - P(target has c | visible unseen-pool prior)))`

`score += threat_target_bonus * threat_excess`, with `threat_target_bonus=3.0`. Existing card weights are unchanged (Kill 0.7, Dodge 0.15, Peach 0.45, draw-two 0.8, dismantle 0.3, steal 0.55, equipment 0.2-0.25). No other scoring term, legal action, or rule changes.

Compared `deck_prior`, `state_only`, and `history_plus_state` under `standard` (bonus 0) and `threat_emphasis` (bonus 3). Six information-mode matchups plus three within-mode scoring matchups, 100 games each (50 seeds with team sides swapped): 900 games total. Other agent parameters were held constant. No training, search, or probability calibrator was used.

## Results

Win/draw/loss is from team A's perspective. Each matchup contains 100 games.

| A vs B | A W/D/L | A score rate | Paired-seed bootstrap 95% interval |
|---|---:|---:|---:|
| deck_prior_standard vs state_only_standard | 49/0/51 | 49% | 46%-52% |
| deck_prior_standard vs history_plus_state_standard | 48/0/52 | 48% | 43%-53% |
| state_only_standard vs history_plus_state_standard | 49/0/51 | 49% | 45%-52% |
| deck_prior_threat_emphasis vs state_only_threat_emphasis | 49/0/51 | 49% | 45%-52% |
| deck_prior_threat_emphasis vs history_plus_state_threat_emphasis | 48/0/52 | 48% | 43%-53% |
| state_only_threat_emphasis vs history_plus_state_threat_emphasis | 49/0/51 | 49% | 45%-52% |
| deck_prior_standard vs deck_prior_threat_emphasis | 50/0/50 | 50% | 50%-50% |
| state_only_standard vs state_only_threat_emphasis | 50/0/50 | 50% | 50%-50% |
| history_plus_state_standard vs history_plus_state_threat_emphasis | 50/0/50 | 50% | 50%-50% |

Information-mode results were identical under both scoring settings. No win-rate improvement was observed for threat emphasis. The same-mode standard/emphasis head-to-heads were all 50-50. Their intervals collapse to 50% because every observed seed-pair mean is exactly 0.5. Swapping sides does not force this for different policies, and equal outcomes do not imply identical actions. Resampling these observed blocks cannot quantify variation in unobserved seed pairs. The result is no observed outcome difference on this test set, not a proof of a zero effect.

## Interpretation and limitations

1. This test does not show that raising the coefficient to 3.0 improves overall win rate. It also does not show that inference is useless; information-mode scores remain near even and intervals are broad.
2. The threat term is zero by construction for `deck_prior`. It is also zero for `state_only`, because its target probability equals the visible unseen-pool prior. The new term can only be nonzero for `history_plus_state` when exact seat-specific card information is known.
3. The original experiment did not record per-decision diagnostics. The 2026-12-09 replay audit now shows that action traces changed in 6/100 games against deck_prior and 5/100 against state_only, while all outcomes remained the same. See SCORING_COMPARISON_AUDIT_20261209.md for counts and limitations.
4. This was an ablation, not parameter search; we did not select a coefficient using the same games reported here. A useful next experiment should add action-level diagnostics and evaluate on independent seeds rather than simply increasing the coefficient.
5. The reported intervals use paired-seed bootstrap. The same-mode standard/emphasis intervals collapse because scores cancel in seat-swapped pairs and should not be treated as significance evidence.

## Reproduction and audit

- Command: `python -u -m experiments.evaluation.ablate_scoring_inference --games-per-side 50 --seed 930000 --out generated_data/scoring_inference_ablation_20261208.json`
- Status: complete; 900 per-game records; 9 matchups with 100 games each. JSON stores configuration, seeds, game outcomes, turn counts, elapsed time, and source SHA-256 hashes.
- CLI check: `python -m experiments.evaluation.ablate_scoring_inference --help` succeeded.
- Full test suite: `python -m unittest discover -s tests -v`; 43 tests passed.
- Script: `experiments/evaluation/ablate_scoring_inference.py`.
- Per-game data and summary: `generated_data/scoring_inference_ablation_20261208.json`.

## Audit correction (2026-12-09)

All 900 original games were replayed and verified before the resume-validation fix. See `SCORING_COMPARISON_AUDIT_20261209.md` and `generated_data/scoring_comparison_audit_20261209.json`. Two scoring comparisons are identical-policy controls by construction; the historical mode changes some actions. The resume fix changes the runner hash only, so new runs must use a new output file.
