import unittest, json
from pathlib import Path
from sgs2v2.engine import Game
from experiments.data.generate_probability_samples_v3 import unseen_counts
from sgs2v2.agents.probability.agent import HeuristicAgent, visible_unseen_counts


class HeuristicAgentTests(unittest.TestCase):
    def test_unseen_reconstruction_matches_engine_truth_without_using_it(self):
        for seed in range(20):
            game=Game(seed+991); steps=0
            while not game.terminal:
                for seat in range(4):
                    obs=game.observe(seat)
                    self.assertEqual(visible_unseen_counts(obs), unseen_counts(game,seat))
                game.step(game.policy_rng.choice(game.legal_actions())); steps+=1
                if steps>1000: self.fail("unexpectedly long game")

    def test_agent_only_returns_legal_actions_and_completes_games(self):
        agent=HeuristicAgent()
        for seed in range(20):
            game=Game(seed+1100)
            while not game.terminal:
                obs=game.observe(game.current)
                action=agent.choose_action(obs)
                self.assertIn(action, game.legal_actions())
                game.step(action)

    def test_calibrated_all_card_model_loads(self):
        path=Path("generated_data/probability_calibrator_all_cards.json")
        if not path.exists(): self.skipTest("all-card calibrator not fitted yet")
        model=json.loads(path.read_text(encoding="utf-8"))
        agent=HeuristicAgent(calibrator=model)
        self.assertIsNotNone(HeuristicAgent(calibrator=path).calibrator)
        game=Game(19)
        self.assertIn(agent.choose_action(game.observe(game.current)), game.legal_actions())

if __name__=="__main__":unittest.main()

