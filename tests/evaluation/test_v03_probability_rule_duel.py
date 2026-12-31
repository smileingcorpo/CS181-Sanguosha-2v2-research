import unittest
from copy import deepcopy

from experiments.evaluation.v03_probability_rule_duel import (
    LateDuelFixedRuleAgent, certified_no_kill, duel_options, no_kill_probabilities, play_game,
)
from tests.engine.test_physical_cards import setup_game


class ProbabilityRuleDuelTests(unittest.TestCase):
    def test_safe_duel_preserves_priorities_and_damage(self):
        g = setup_game({0: ["duel", "weapon"], 2: ["kill"]})
        agent = LateDuelFixedRuleAgent("history")
        obs = g.observe(0)
        self.assertEqual(agent.choose_action(obs)["type"], "equip")
        self.assertIsNone(agent.last_override)
        g.step(agent.choose_action(obs), return_obs=False)
        obs = g.observe(0)
        self.assertEqual(LateDuelFixedRuleAgent("fixed").choose_action(obs)["type"], "end_play")
        action = agent.choose_action(obs)
        self.assertEqual(action, {"type": "use_duel", "target": 1})
        self.assertEqual(agent.last_override, 1.0)
        g.step(action, return_obs=False)
        self.assertEqual(g.players[1]["hp"], 3)

    def test_decline_and_acquisitions_are_not_certainty(self):
        prior = {"kind": "no_response_kill", "seat": 1}
        self.assertEqual(certified_no_kill([{"kind": "decline_response", "seat": 1, "card": "kill"}]), set())
        self.assertEqual(certified_no_kill([prior, {"kind": "discard", "seat": 1}]), {1})
        for event in ({"kind": "draw", "seat": 1}, {"kind": "grace_pick", "seat": 1},
                      {"kind": "steal_attempt", "source": 1}, {"kind": "stolen_equipment", "source": 1}):
            self.assertEqual(certified_no_kill([prior, event]), set())

    def test_nonempty_certainty_from_history_and_observation_boundary(self):
        g = setup_game({0: ["duel"], 1: ["dodge"], 2: ["kill", "kill"]})
        g._event("no_response_kill", seat=1)
        obs = g.observe(0)
        fixed = LateDuelFixedRuleAgent("fixed").choose_action(obs)
        probabilities = no_kill_probabilities(obs, duel_options(obs, fixed))
        self.assertLess(probabilities[1]["state"], 1.0)
        self.assertEqual(probabilities[1]["history"], 1.0)
        a = LateDuelFixedRuleAgent("certain")
        action = a.choose_action(obs)
        self.assertEqual(action, {"type": "use_duel", "target": 1})
        g.players[2]["hand"][0], g.deck[0] = g.deck[0], g.players[2]["hand"][0]
        self.assertEqual(obs, g.observe(0))
        self.assertEqual(action, a.choose_action(deepcopy(obs)))

    def test_real_game_audits(self):
        row = play_game({"group": "history", "seed": 380910000, "team": 0})
        self.assertIn(row["result"], {"win", "loss", "draw"})
        self.assertGreater(row["candidate_decisions"], 0)


if __name__ == "__main__":
    unittest.main()
