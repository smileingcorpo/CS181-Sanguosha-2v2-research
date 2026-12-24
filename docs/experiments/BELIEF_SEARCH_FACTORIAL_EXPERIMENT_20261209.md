# Search depth ? leaf evaluator factorial experiment

Date: 2026-12-09

## Question
Do the three existing leaf evaluation functions (`hp_only`, `material`, `tactical`) behave differently as search depth changes? The previous experiment measured depth mostly under `material` and evaluator changes only at depth 3, so it could not estimate their interaction.

## Design
- Full factorial: depths 1?5 ? the three unchanged evaluators (15 search profiles).
- Shared frozen default HeuristicAgent opponent, engine/rules, 8 sampled hidden worlds per decision, and random seed blocks.
- Each profile plays both candidate team assignments for each seed, controlling seat/team advantage.
- Each decision edge counts toward depth, including responses and discards. Search remains sampled-world team minimax with alpha-beta; evaluation is at the depth frontier.
- Primary outcome: paired team score (win=1, draw=0.5, loss=0). Report per-profile rate, paired seed bootstrap intervals, decision latency, and node counts.
- Contrasts: evaluators vs `material` within each depth; depths vs depth 1 within each evaluator.
- Long-run budget: 8 active hours, 3 worker processes; complete in-flight games and preserve resumable checkpoints. A cell with fewer than 100 matched seed pairs will be labeled exploratory.

## Interpretation limits
This measures performance against one frozen heuristic opponent, not general strength. The sampled hidden worlds induce a perfect-information approximation inside each search rollout. The evaluator variants are the project's current simple leaf scores, not a calibrated win-probability model.

## Execution record
Implementation: `experiments/search/benchmark_search_depth.py --full-factorial`; the run's `report.json`, `STATUS.md`, `games/`, and `progress/` contain exact source hashes, configurations, per-game records, and checkpoints. Results will be appended after the run ends.

## Continuation, 2026-12-10

The first run ended after 8.220 hours, with 976 completed games. Its common fully matched subset is 30 seeds ? 2 candidate teams = 60 games per profile. The extra incomplete seed is retained.

Continuation targets 100 complete seed pairs (200 games per profile) for all 16 profiles, reusing the prior games and filling only missing jobs. There is no wall-time cutoff. It uses three workers and the same seed range starting at 960000, samples, profiles, opponent and source files. The runner checks the original recorded source hashes and runs from a frozen Python source snapshot. Per-game output and periodic summaries are checkpointed; a restarted runner skips saved games, after verifying that no old runner is active and handling a stale lock if necessary.

The continuation directory is `generated_data/search_tree_factorial_200games_20261210/`. `win_rate_60games_initial.png` preserves the initial figure, while `win_rate_by_depth.png` updates as complete seed pairs accumulate. Curves show wins divided by games (draws do not count as wins); shaded areas are 95% paired-seed bootstrap intervals for each curve, not intervals for differences between curves. `combined_summary.json` includes score rates and paired evaluator contrasts. Results remain specific to the frozen heuristic opponent and sampled-world approximate minimax.

Command: `python -B -u -m experiments.continue_search_factorial --original <original_run_directory> --output <continuation_directory> --target-seeds 100 --workers 3`, executed from the continuation source snapshot (which retains the original module layout). The current workspace entry is `experiments.search.continue_search_factorial`; old runs must resume with the frozen snapshot and its original command. Full suite: 60 tests passed before launch.

## Checkpoint recovery, 2026-12-10

Progress inspection found no surviving Python processes. Last saved progress was 2026-12-10 03:29 Asia/Shanghai; Windows reported last boot at 03:40. A restart is confirmed; Windows Update as the cause was not independently verified.

All 1,321 completed per-game JSON records loaded successfully without duplicate keys. There were 40 fully matched seed pairs (80 comparable games per profile), plus partially completed pairs. The target remains 100 pairs, 200 games per profile, 3,200 games total.

At 12:01 Asia/Shanghai, archived the stale runner lock and resumed from the same frozen source snapshot with three workers and no time limit. Previously completed games are skipped; interrupted unsaved games restart from their seeds. Original logs are preserved, and resume logs use separate timestamped names. Launch record: `generated_data/search_tree_factorial_200games_20261210/launch_resume_20261210_120140.json`.
