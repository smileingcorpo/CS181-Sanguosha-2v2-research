"""Observation-only fixed-rule continuation for Monte Carlo simulations.

This models every simulated seat with the same existing, untuned rule scorer.
It is not an identification of the actual opponent. Unknown hands are sampled
upstream; a simulated player sees only its own sampled hand and public state.
The original random-continuation agents are deliberately left unchanged.
"""
from __future__ import annotations

from sgs2v2.agents.probability.agent import HeuristicAgent
from sgs2v2.physical import PhysicalGame


class RuleContinuationMixin:
    """Replace only the tree-external continuation, not root/tree selection."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # Simulated logs are cleared by the original tree implementation. State
        # only is explicit: do not pretend to have a complete simulated history.
        # The policy is stateless, so this one instance is safe for all seats.
        self.continuation_policy = HeuristicAgent(inference_mode="state_only")
        self.last_continuation_counts = {}

    def begin(self, obs):
        seed = super().begin(obs)
        self.last_continuation_counts = {"steps": 0, "rule_choices": 0, "forced": 0}
        return seed

    def random_tail(self, game, depth, rng):
        """Historical hook name retained; this tail uses fixed rules, not RNG."""
        prev_record = getattr(game, "record_log", True)
        if hasattr(game, "record_log"):
            game.record_log = False
        try:
            while (not game.terminal and depth < self.horizon
                   and self.last_stats.engine_steps < self.budget):
                actions = game.legal_actions()
                if len(actions) == 1:
                    action = actions[0]
                    self.last_continuation_counts["forced"] += 1
                else:
                    if isinstance(game, PhysicalGame):
                        observation = game.observe(game.current, include_details=False, legal_actions=actions)
                    else:
                        observation = game.observe(game.current, legal_actions=actions)
                    action = self.continuation_policy.choose_action(observation)
                    self.last_continuation_counts["rule_choices"] += 1
                if action not in actions:
                    raise RuntimeError("Continuation policy selected an illegal action")
                self.step(game, action)
                self.last_continuation_counts["steps"] += 1
                game.log.clear()
                depth += 1
        finally:
            if hasattr(game, "record_log"):
                game.record_log = prev_record
        return depth

    def diagnostics(self):
        result = super().diagnostics()
        result["continuation"] = {"policy": "fixed_rule_state_only",
                                  "counts": dict(self.last_continuation_counts)}
        return result
