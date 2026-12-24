"""Flat belief Monte Carlo with observation-only fixed-rule continuation."""
from .budgeted import BudgetedFlatRolloutAgent
from .continuation import RuleContinuationMixin


class RuleGuidedFlatRolloutAgent(RuleContinuationMixin, BudgetedFlatRolloutAgent):
    """Same posterior, root allocation, budget and leaf score as the baseline."""
