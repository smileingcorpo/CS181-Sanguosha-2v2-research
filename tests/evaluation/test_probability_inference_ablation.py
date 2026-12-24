import unittest
from sgs2v2.engine import Game
from sgs2v2.agents.probability.agent import AgentParams, HeuristicAgent, observe_beliefs

class ProbabilityInferenceAblationTests(unittest.TestCase):
    def test_prior_only_ignores_public_depletion_and_history(self):
        game = Game(9281)
        obs = game.observe(game.current)
        prior = observe_beliefs(obs, mode="prior_only")
        changed = dict(obs)
        changed["discard_pile"] = obs["discard_pile"] + ["dodge"] * 4
        prior_changed = observe_beliefs(changed, mode="prior_only")
        self.assertEqual(prior, prior_changed)
        full = observe_beliefs(obs, mode="full")
        self.assertNotEqual(prior, full)

    def test_evidence_layers_are_separated(self):
        game = Game(9283)
        obs = game.observe(game.current)
        deck = observe_beliefs(obs, mode="deck_prior")
        state = observe_beliefs(obs, mode="state_only")
        changed = dict(obs)
        changed["discard_pile"] = obs["discard_pile"] + ["dodge"]
        self.assertEqual(deck, observe_beliefs(changed, mode="deck_prior"))
        self.assertNotEqual(state, observe_beliefs(changed, mode="state_only"))

        historical = dict(obs)
        historical["log"] = list(obs["log"]) + [
            {"kind": "stolen_hand", "source": 1, "target": 0, "card": "dodge"}]
        state_without_history = observe_beliefs(historical, mode="state_only")
        state_with_history = observe_beliefs(historical, mode="history_plus_state")
        self.assertEqual(state, state_without_history)
        self.assertEqual(state_with_history[1]["dodge"], 1.0)

    def test_prior_only_agent_remains_legal(self):
        game = Game(9282)
        agent = HeuristicAgent(AgentParams(), inference_mode="prior_only")
        self.assertIn(agent.choose_action(game.observe(game.current)), game.legal_actions())

    def test_reject_unknown_mode(self):
        with self.assertRaises(ValueError):
            HeuristicAgent(inference_mode="none")

if __name__ == "__main__":
    unittest.main()
