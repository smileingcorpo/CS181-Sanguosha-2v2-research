# Long-run 2v2 policy round-robin benchmark

## Purpose

Compare the current policy families against one another under the same simplified 2v2 engine. This fills a gap left by one-sided benchmark runs: it measures direct cross-play and checks whether probability calibration or hand-tuned styles produce a repeatable edge over the frozen balanced heuristic.

## Method

- Tool: `round_robin_benchmark.py`
- Engine/rules: current `sgs2v2_engine.py` / simplified 2v2 rules v0.1.
- Policies: `random`, `weak`, `balanced` (current default heuristic), `aggressive`, `defensive`, and `calibrated` (balanced parameters plus the frozen all-card probability calibrator).
- For each matchup and each seed, play twice with the same seed, swapping which team each policy controls. Thus each matchup has 150 paired seed blocks / 300 games.
- Reported score is 1 for a win, 0.5 for a draw, and 0 for a loss. Confidence intervals are percentile bootstrap intervals over paired seed blocks.
- No policy receives hidden cards through the benchmark; heuristic policies act through `Game.observe(seat)`.
- The JSON file is checkpointed after each completed matchup.

## Results

Full machine-readable results: `generated_data/round_robin_longrun.json`.

| Policy A | Policy B | A score rate | Paired 95% bootstrap CI | A W/D/L |
|---|---|---:|---:|---:|
| random | weak | 81.8% | [78.3%, 85.2%] | 207 / 77 / 16 |
| random | balanced | 0.5% | [0.0%, 1.3%] | 1 / 1 / 298 |
| random | aggressive | 0.7% | [0.0%, 1.7%] | 2 / 0 / 298 |
| random | defensive | 0.2% | [0.0%, 0.5%] | 0 / 1 / 299 |
| random | calibrated | 0.3% | [0.0%, 1.0%] | 1 / 0 / 299 |
| weak | balanced | 1.5% | [0.3%, 2.8%] | 3 / 3 / 294 |
| weak | aggressive | 2.0% | [0.8%, 3.5%] | 3 / 6 / 291 |
| weak | defensive | 2.2% | [0.8%, 3.8%] | 4 / 5 / 291 |
| weak | calibrated | 1.3% | [0.3%, 2.5%] | 2 / 4 / 294 |
| balanced | aggressive | 52.0% | [49.0%, 55.3%] | 156 / 0 / 144 |
| balanced | defensive | 50.3% | [47.0%, 53.7%] | 151 / 0 / 149 |
| balanced | calibrated | 50.7% | [49.0%, 52.7%] | 152 / 0 / 148 |
| aggressive | defensive | 47.0% | [44.0%, 50.0%] | 141 / 0 / 159 |
| aggressive | calibrated | 48.7% | [45.7%, 51.7%] | 146 / 0 / 154 |
| defensive | calibrated | 50.0% | [47.0%, 53.0%] | 150 / 0 / 150 |

## Interpretation and limitations

1. The frozen balanced heuristic decisively outperforms random and the intentionally weakened heuristic in this environment. That supports using it as the primary non-learning baseline, while retaining random as a sanity-check baseline.
2. The alternative heuristic styles are closely matched: all their 95% intervals include 50% in direct comparisons. The 52.0% balanced-over-aggressive estimate is not conclusive at this sample size.
3. Calibration has no demonstrated win-rate advantage here: calibrated vs balanced is 50.7%, with an interval spanning 50%. This is consistent with earlier findings that better card-probability calibration does not automatically improve action choices or match outcomes.
4. Random vs weak has many draws (77/300) and a long mean game length, unlike matchups against the more effective heuristics. This reveals a practical weakness of random play: it can prolong games and hit the engine's turn cap. Draws are scored as half-points.
5. These are comparisons among variants of one hand-built policy in a small custom ruleset, not evidence about full Sanguosha or about MAPPO/MCTS. 300 games per matchup gives useful initial evidence, not a definitive ranking. A future final evaluation should use a larger held-out seed set and report paired uncertainty.

## Reproduction

```powershell
python -m experiments.evaluation.round_robin_benchmark --games-per-side 150 --seed 320000 --out generated_data/round_robin_longrun.json
```

The full run tested 15 pairings, 4,500 games, and took 377.2 seconds on the current machine. The repository's 33 unit tests also passed after adding the benchmark.
