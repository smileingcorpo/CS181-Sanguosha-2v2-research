import unittest
from collections import Counter

from sgs2v2.agents.rollout.agent import BeliefRolloutAgent
from sgs2v2.agents.probability.agent import visible_unseen_counts
from sgs2v2.engine import Game


class BeliefRolloutAgentTests(unittest.TestCase):
    def test_choose_returns_legal_action_and_does_not_mutate_game(self):
        game = Game(41)
        before = game.full_state()
        action = BeliefRolloutAgent(samples=2, seed=9).choose_action(game)
        self.assertIn(action, game.legal_actions())
        self.assertEqual(before, game.full_state())

    def test_determinization_conserves_cards_and_public_counts(self):
        game = Game(42)
        viewer = game.current
        obs = game.observe(viewer)
        agent = BeliefRolloutAgent(samples=1)
        unseen = visible_unseen_counts(obs)
        from sgs2v2.inference.belief_sampling import sample_hidden_hands
        from sgs2v2.inference.private_card_knowledge import known_cards_by_seat
        sizes = {p["seat"]: p["hand_count"] for p in obs["players"]
                 if p["alive"] and p["seat"] != viewer}
        worlds = sample_hidden_hands(unseen, sizes,
            known_cards_by_seat(obs["log"], viewer), samples=1, seed=5)
        sim = agent._complete_hidden_state(game, viewer, unseen, worlds[0], seed=12)
        self.assertEqual(sim.card_conservation(), game.card_conservation())
        self.assertEqual(len(sim.deck), obs["deck_count"])
        self.assertEqual(sim.players[viewer]["hand"], game.players[viewer]["hand"])
        for seat, size in sizes.items():
            self.assertEqual(len(sim.players[seat]["hand"]), size)

    def test_seeded_agent_reproducible(self):
        game = Game(43)
        one = BeliefRolloutAgent(samples=2, seed=123).choose_action(game)
        two = BeliefRolloutAgent(samples=2, seed=123).choose_action(game)
        self.assertEqual(one, two)


if __name__ == "__main__":
    unittest.main()



