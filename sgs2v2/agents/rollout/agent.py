"""Belief-sampling plus simple random-rollout baseline (not tree search)."""
from __future__ import annotations
from collections import Counter
import random
from typing import Any

from sgs2v2.inference.belief_sampling import sample_hidden_hands
from sgs2v2.agents.probability.agent import visible_unseen_counts
from sgs2v2.inference.private_card_knowledge import known_cards_by_seat
from sgs2v2.engine import Game


class BeliefRolloutAgent:
    """Choose the legal action with the best sampled terminal outcome.

    At each real decision this agent:
      1. samples hidden hands using only the current player's observation;
      2. tries each legal action in each sampled completion;
      3. completes each game with uniformly random legal actions;
      4. chooses the action with the highest mean team score.

    This is a deliberately simple determinization/rollout baseline. It has no
    hand-built action-value heuristic, learned policy, or MCTS tree.
    """
    def __init__(self, samples: int = 4, seed: int = 1, decision_cap: int = 10000):
        if samples <= 0:
            raise ValueError("samples must be positive")
        if decision_cap <= 0:
            raise ValueError("decision_cap must be positive")
        self.samples = samples
        self.seed = seed
        self.decision_cap = decision_cap
        self.decisions = 0

    def choose_action(self, game: Game, viewer: int | None = None) -> dict[str, Any]:
        viewer = game.current if viewer is None else viewer
        if viewer != game.current:
            raise ValueError("viewer must be the current player")
        obs = game.observe(viewer)
        actions = obs["legal_actions"]
        if not actions:
            raise ValueError("No legal actions at a decision node")
        world_seed = self.seed + self.decisions * 104729
        self.decisions += 1  # Preserve seeds for subsequent multi-action decisions.
        if len(actions) == 1:
            return actions[0]
        unseen = visible_unseen_counts(obs)
        hand_sizes = {p["seat"]: p["hand_count"] for p in obs["players"]
                      if p["alive"] and p["seat"] != viewer}
        known = known_cards_by_seat(obs.get("log", []), viewer)
        worlds = sample_hidden_hands(
            unseen, hand_sizes, known, samples=self.samples, seed=world_seed
        )

        means = []
        for action_index, action in enumerate(actions):
            total = 0.0
            for sample_index, sampled_hands in enumerate(worlds):
                rollout_seed = world_seed + sample_index * 1000003
                sim = self._complete_hidden_state(game, viewer, unseen, sampled_hands, rollout_seed)
                if action not in sim.legal_actions():
                    raise AssertionError("determinization changed the acting player's legal actions")
                sim.step(action)
                total += self._random_rollout(sim, obs["team"], rollout_seed)
            means.append(total / self.samples)
        # Stable tie break follows the environment's legal-action order.
        return actions[max(range(len(actions)), key=lambda i: (means[i], -i))]

    @staticmethod
    def _complete_hidden_state(game: Game, viewer: int, unseen_counts: dict[str, int],
                               sampled_hands: dict[int, dict[str, int]], seed: int) -> Game:
        """Build a sampled state without consulting the true hidden allocation."""
        if game.ruleset == "v0.3":
            from sgs2v2.agents.search.agent import complete_observation
            sim = complete_observation(game.observe(viewer), sampled_hands, seed)
            sim.rng = random.Random(seed ^ 0xA17E)
            sim.policy_rng = random.Random(seed ^ 0x5A17)
            if sim.card_conservation() != game.card_conservation():
                raise ValueError("physical determinization violates card conservation")
            return sim
        sim = game.clone()
        sampled_seats = set(sampled_hands)
        for player in sim.players:
            seat = player["seat"]
            if seat == viewer:
                continue
            if seat in sampled_seats:
                player["hand"] = [card for card, count in sampled_hands[seat].items()
                                  for _ in range(count)]
            else:
                # Dead players have no hidden hand in this ruleset.
                player["hand"] = []

        remaining = Counter(unseen_counts)
        for hand in sampled_hands.values():
            remaining.subtract(hand)
        if any(count < 0 for count in remaining.values()):
            raise ValueError("sampled hidden hands exceed the visible unseen-card pool")
        sim.deck = [card for card, count in remaining.items() for _ in range(count)]
        if len(sim.deck) != game.observe(viewer)["deck_count"]:
            raise ValueError("sampled deck size does not match public deck count")
        rng = random.Random(seed ^ 0x51A7)
        rng.shuffle(sim.deck)
        sim.rng = random.Random(seed ^ 0xA17E)
        sim.policy_rng = random.Random(seed ^ 0x5A17)
        if sim.card_conservation() != game.card_conservation():
            raise ValueError("determinized state violates card conservation")
        return sim

    def _random_rollout(self, sim: Game, team: int, seed: int) -> float:
        # Separate continuation randomness from sampled-state/deck randomness.
        sim.policy_rng = random.Random(seed ^ 0xC0FFEE)
        decisions = 0
        while not sim.terminal:
            actions = sim.legal_actions()
            if not actions:
                raise RuntimeError("nonterminal rollout state has no legal action")
            sim.step(sim.policy_rng.choice(actions))
            decisions += 1
            if decisions > self.decision_cap:
                raise RuntimeError("rollout decision cap exceeded")
        if sim.winner is None:
            return 0.5
        return float(sim.winner == team)
