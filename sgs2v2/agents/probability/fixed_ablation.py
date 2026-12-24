"""Observation-only ablations of the legacy probability-guided fixed policy.

The fixed policy, inference and scorer remain unmodified. Modes change only
where that same scorer is allowed to override the fixed recommendation.
"""
from sgs2v2.agents.baselines.fixed import FixedRuleAgent
from sgs2v2.agents.probability.belief_fixed import TACTICAL
from sgs2v2.agents.probability.agent import observe_beliefs
from sgs2v2.agents.probability.physical_agent import PhysicalProbabilityAgent
from sgs2v2.inference.physical_beliefs import sample_physical_beliefs

MODES = ("fixed", "target_only", "gate_only", "combined")


class ProbabilityFixedAblation(FixedRuleAgent):
    def __init__(self, mode="combined", samples=64, seed=1):
        if mode not in MODES:
            raise ValueError("Unknown override mode")
        if type(samples) is not int or samples < 1:
            raise ValueError("samples must be a positive integer")
        self.mode, self.samples, self.seed = mode, samples, seed
        self.decisions = 0
        self.scorer = PhysicalProbabilityAgent(samples=samples, seed=seed, joint_aoe=True)
        self.last_trace = None
        self.last_beliefs = None
        self.last_card_beliefs = None

    def choose_action(self, obs):
        if obs.get("ruleset") != "v0.3":
            raise ValueError("Requires v0.3")
        fixed = super().choose_action(obs)
        self.last_trace = {"mode": self.mode, "fixed": fixed, "chosen": fixed,
                           "evaluated": [], "rejected_types": [], "changed": False}
        self.last_beliefs = self.last_card_beliefs = None
        if self.mode == "fixed" or fixed["type"] not in TACTICAL:
            return fixed
        seed = self.seed + self.decisions * 104729
        self.decisions += 1
        self.last_beliefs = sample_physical_beliefs(obs, self.samples, seed)
        self.last_card_beliefs = observe_beliefs(obs, mode="history_plus_state")
        legal = list(obs["legal_actions"])
        action, excluded = fixed, set()
        while action["type"] in TACTICAL and action["type"] not in excluded:
            kind = action["type"]
            # Gate-only must judge the original target, not the best target.
            choices = ([action] if self.mode == "gate_only" else
                       [a for a in legal if a["type"] == kind])
            scored = [(self.score_action(obs, a), i, a) for i, a in enumerate(choices)]
            self.last_trace["evaluated"].extend(
                {"action": a, "score": value} for value, _, a in scored)
            value, _, best = max(scored, key=lambda row: (row[0], -row[1]))
            if self.mode == "target_only" or value > 0.:
                action = best
                break
            excluded.add(kind)
            self.last_trace["rejected_types"].append(kind)
            remaining = [a for a in legal if a["type"] not in excluded]
            if not remaining:
                action = fixed
                break
            action = super().choose_action({**obs, "legal_actions": remaining})
        self.last_trace.update(chosen=action, changed=action != fixed)
        return action

    def score_action(self, obs, action):
        if self.last_beliefs is None:
            raise ValueError("No sampled beliefs for this decision")
        return self.scorer.score_physical_action(
            obs, action, self.last_card_beliefs, self.last_beliefs)
