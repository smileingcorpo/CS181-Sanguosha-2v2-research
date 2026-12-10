# Sanguosha 2v2 AI Spectator

Run from the repository root with `python -B -m viewer.server`, then open http://127.0.0.1:8765/.

The page supports step-by-step play, auto-play/pause, fixed seeds, and agent selection for each team. Both team panels explain the information available, each decision stage, evaluation method, and limitations.

The spectator board reveals all four hands for human observation. Agents still receive only `Game.observe(seat)`. Red team occupies seats 1 and 4; Blue team seats 2 and 3.

Agents: heuristic action scoring with three belief modes; sampled-hidden-hand full-width team minimax with alpha-beta and selectable depth/evaluator; belief-sampled random full-game rollout (not MCTS); uniform random legal-action baseline.

The server binds only to 127.0.0.1 and uses the existing simplified rules engine.
