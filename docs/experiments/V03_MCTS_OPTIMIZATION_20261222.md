# v0.3 ISMCTS Optimization Study: 2026-12-22

## Question

Does a more informative rollout policy, an observation-only root prior, or a
tactical nonterminal leaf evaluator improve the current single-observer ISMCTS
under the expanded v0.3 card rules?

The study is not intended to prove that MCTS is generally superior. It measures
these specific implementations against the current fixed-rule and structured
probability opponents.

## Implemented Variants

| Variant | Tree selection | Continuation outside selected tree prefix | Nonterminal leaf |
|---|---|---|---|
| `random_material` | Availability UCT, `c=sqrt(2)` | Uniform random legal action | Material |
| `rule_material` | Availability UCT, `c=sqrt(2)` | Existing state-only fixed rule | Material |
| `prior_rule_material` | Availability UCT plus root prior, strength `1.0` | Existing state-only fixed rule | Material |
| `rule_tactical` | Availability UCT, `c=sqrt(2)` | Existing state-only fixed rule | Tactical |

The root prior is a temperature-4 softmax over the existing fixed-rule action
scores. It uses only the actual acting player's observation and is applied only
at the root. Tree nodes for allies and opponents do not get a prior based on
their sampled private cards. A zero prior strength preserves the historical
MCTS path and is the default for existing callers.

## Evaluation Design

- Rules: v0.3.
- Opponents: `FixedRuleAgent` and the frozen `structure_111` probability-plus-rule
  policy, with 32 posterior physical samples.
- Budgets: 1,024, 4,096, and 16,384 simulated explicit engine decisions per
  non-forced real choice.
- Horizon: 128 explicit decisions per simulation.
- Replication: 60 seeds for every variant, budget, and opponent; each seed is
  played twice with candidate team assignments swapped.
- Total: 2,880 games, excluding the separate smoke test.
- Common random streams are assigned across MCTS variants by seed and seat.
- Every choice checks exact budget accounting; every real game checks card
  conservation and legal actions.
- Results report wall-clock cost as well as game outcomes. Equal engine-step
  budgets are not claimed to be equal wall-clock time.
- No checkpoint selection or parameter tuning occurs on benchmark results.
- Completed swapped-team pairs are written individually and retained for resume.
- Source SHA-256 values are recorded before and rechecked after evaluation.

Primary outcome is team score rate: win=1, draw=0.5, loss=0. Paired bootstrap
intervals resample complete seed blocks, including the swapped-team games.
Win rates are reported separately so scoring and outright wins are not confused.

## Commands

Smoke test:

```powershell
python -B -m experiments.evaluation.v03_mcts_optimization `
  --out generated_data/v03_mcts_optimization_smoke_rootprior_20261222 `
  --pairs 1 --budgets 32 --workers 2
```

Formal run:

```powershell
python -B -m experiments.evaluation.v03_mcts_optimization `
  --out generated_data/v03_mcts_optimization_formal_20261222 `
  --pairs 60 --budgets 1024 4096 16384 --workers 6
```

Resume an interrupted run with the exact same settings and `--resume`.

## Outputs

- `manifest.json`: configuration and source hashes.
- `pairs/<group>/<seed>.json`: atomic, complete seat-swapped pair checkpoints.
- `status.json`: durable progress and completion state.
- `summary.json` and `REPORT.md`: group results and paired contrasts.
- `mcts_optimization.png` and `.pdf`: score-rate curves with paired intervals.
- `audit.json`: final information-boundary, budget, conservation, coverage, and
  source-hash checks.
- `generated_data/v03_mcts_optimization_logs_20261222/`: controller stdout/stderr.

Interpretation must keep the factors separate: `rule_material - random_material`
tests continuation, `prior_rule_material - rule_material` tests root allocation,
and `rule_tactical - rule_material` tests the leaf evaluator. A positive result
against one opponent does not establish broad superiority.
