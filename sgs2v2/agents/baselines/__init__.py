"""Untrained, observation-only reference policies."""
from .fixed import FixedRuleAgent
from .random import RandomAgent

__all__ = ["FixedRuleAgent", "RandomAgent"]
