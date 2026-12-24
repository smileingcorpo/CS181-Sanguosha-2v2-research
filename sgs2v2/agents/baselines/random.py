"""Uniform legal-action sampling with one private RNG per seat."""
import random


class RandomAgent:
    def __init__(self, seed=1):
        self.rng = random.Random(seed)

    def choose_action(self, obs):
        actions = obs.get("legal_actions", [])
        if not actions:
            raise ValueError("No legal actions")
        return self.rng.choice(actions)
