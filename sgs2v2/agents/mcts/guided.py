"""Single-root-observer ISMCTS with fixed-rule tree-external continuation."""
from .agent import InformationSetMCTSAgent
from sgs2v2.agents.rollout.continuation import RuleContinuationMixin


class RuleGuidedInformationSetMCTSAgent(RuleContinuationMixin, InformationSetMCTSAgent):
    """UCT and observation branching are unchanged; no real opponent access."""
