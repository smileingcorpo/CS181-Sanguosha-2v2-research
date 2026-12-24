# Probability inference + simple rollout baseline

This is the minimal action-selection baseline for the originally proposed probability-inference idea.

## Decision procedure

At the current information state, the agent obtains unseen card counts and exact-card facts from the acting player's observation/history. It samples complete hidden-hand assignments without replacement. For every legal action, it applies that action to each sampled completion, then lets all seats choose uniformly among legal actions until terminal. It selects the action with the highest average team outcome (win=1, draw=0.5, loss=0).

The continuation policy is intentionally random and fixed. There is no heuristic action score, trained action policy, hand-tuned opponent model, or search tree. Hidden-state completion uses the sampled hands and residual unknown deck; it does not use the real hidden allocation as a belief input.

## How this differs from the heuristic agent

- `heuristic_agent.py` directly scores legal actions with hand-designed values and uses card beliefs as one feature.
- `belief_rollout_agent.py` uses beliefs to sample possible worlds, and evaluates each action by its sampled downstream terminal results under a fixed random rollout policy.

Both agents already use probability inference. This comparison contrasts belief sampling with random terminal rollouts against probability-informed hand-built action scoring; it does not isolate the benefit of probability inference itself. A separate control with the same scoring rules and an explicitly defined probability-input ablation would be needed for that question. It is a determinization/Monte Carlo rollout baseline, **not MCTS**: it has no persistent tree, node visits, UCT selection, or progressive expansion. It is also not a complete probabilistic policy by itself: its action quality depends heavily on the deliberately weak random continuation policy.

## Usage

```python
from sgs2v2.agents.rollout.agent import BeliefRolloutAgent

agent = BeliefRolloutAgent(samples=8, seed=123)
action = agent.choose_action(game)  # game.current acts
```

`choose_action` returns a legal action and does not mutate the real game. Increasing `samples` reduces sampling noise but increases decision cost approximately linearly in sample count and legal-action count.

## Validation status

Unit tests verify legal action output, determinization card conservation/public hand sizes, reproducibility under a fixed seed, and non-mutation of the real game. The paired benchmark is available as `python -m experiments.evaluation.benchmark_belief_rollout`. It swaps the candidate team on each seed, saves individual match outcomes incrementally, and reports wins/draws/losses, win rate, half-draw score rate, paired-seed bootstrap intervals, and decision time. The continuation remains uniformly random in every comparison. Initial results and their limitations are recorded in `BELIEF_ROLLOUT_EVALUATION_20261208.md`.


## Reproduce the initial comparison

From the project root (choose a new output path for each run):

```powershell
python -m experiments.evaluation.benchmark_belief_rollout --samples 4 --games-per-side 10 --seed 860000 --out generated_data/belief_rollout_new_run.json
```

`--games-per-side 10` means ten seed pairs, or twenty matches **per opponent**. Each team has two instances of the same candidate algorithm, with separate per-seat random seeds and decision counters. Both teammates use only their own observation to construct the sampled hands; no calibration file is loaded. The frozen balanced opponent is `HeuristicAgent(AgentParams())`. Random opponents choose uniformly among legal actions. The candidate is not retrained or tuned during evaluation.

The interval resamples whole seed pairs, not individual games. With only ten pairs it is a preliminary uncertainty estimate; when all observed outcomes agree, its interval collapses and must not be interpreted as certainty of winning or losing on new seeds. Seeds used for pilot timing are separate from the main evaluation.

## Future evaluation size and naming clarification

The frozen `HeuristicAgent(AgentParams())` already estimates hidden-card probabilities and uses them in fixed action-scoring formulas. "Frozen rules" describes how its action scoring is specified, not an absence of probability inference or an inability to adapt its action to the current observation. It is the existing probability-plus-fixed-scoring implementation. Neither evaluated agent learns its policy during a match.

The recorded 20-match comparisons remain preliminary. Future evaluations default to 50 seed pairs (100 matches) **per opponent**, swapping teams for each seed. The explicit ten-pair commands above reproduce the historical initial evaluation only. With both default opponents this means 200 matches total. Increasing match count reduces evaluation uncertainty; it does not increase the four samples used to decide each action. The CLI default and README example have been updated; no new matches were launched for this clarification.