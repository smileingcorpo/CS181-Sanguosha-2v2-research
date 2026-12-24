import unittest

from sgs2v2.engine import CARD_COUNTS, DISCARD, DYING_ALLY, Game


class EngineTests(unittest.TestCase):
    def test_setup_and_hidden_observation(self):
        game = Game(seed=7)
        self.assertEqual(sum(CARD_COUNTS.values()), 64)
        self.assertEqual([len(p["hand"]) for p in game.players], [5, 4, 4, 4])
        self.assertEqual(len(game.deck), 47)
        obs = game.observe(0)
        self.assertIsInstance(obs["players"][0]["hand"], list)
        self.assertIsNone(obs["players"][1]["hand"])
        self.assertIsNone(obs["players"][2]["hand"])
        self.assertIsNone(obs["players"][3]["hand"])
        self.assertEqual(game.card_conservation(), CARD_COUNTS)

    def test_distance_and_seat_removal(self):
        game = Game(seed=2)
        self.assertEqual(game.distance(0, 2), 2)
        game.players[0]["equipment"]["offensive_horse"] = "offensive_horse"
        self.assertEqual(game.distance(0, 2), 1)
        game.players[2]["equipment"]["defensive_horse"] = "defensive_horse"
        self.assertEqual(game.distance(0, 2), 2)
        game.players[1]["alive"] = False
        self.assertEqual(game.distance(0, 2), 1)  # three living seats: base 1, horse modifiers cancel
        game.players[0]["equipment"]["offensive_horse"] = None
        self.assertEqual(game.distance(0, 2), 2)

    def test_random_games_finish_and_preserve_cards(self):
        for seed in range(4):
            game = Game(seed=seed)
            result = game.run_random_game()
            self.assertTrue(game.terminal)
            self.assertLessEqual(result["turn_count"], 200)
            self.assertEqual(game.card_conservation(), CARD_COUNTS)

    def test_legal_kill_response_and_damage(self):
        game = Game(seed=3)
        game.players[0]["hand"] = ["kill", "draw2"]
        game.players[1]["hand"] = []
        game.active_uses = game.kills_used = 0
        game.current = 0
        game.phase = "play"
        action = {"type": "use_kill", "target": 1}
        self.assertIn(action, game.legal_actions())
        game.step(action)  # no dodge: automatic damage, then returns to attacker
        self.assertEqual(game.players[1]["hp"], 3)
        self.assertEqual(game.current, 0)
        self.assertEqual(game.phase, "play")
        self.assertEqual(game.kills_used, 1)

    def test_rescue_order(self):
        game = Game(seed=4)
        game.players[0]["hp"] = 0
        game.players[0]["hand"] = ["peach"]
        game.players[3]["hand"] = ["peach"]
        game.players[0]["alive"] = True
        game.players[3]["alive"] = True
        game.pending = {"kind": "dying", "victim": 0, "attacker": 1, "self_passed": False}
        game._kill_attacker = 1
        game.current = 0
        game.phase = "dying_self"
        self.assertIn({"type": "pass"}, game.legal_actions())
        game.step({"type": "pass"})
        self.assertEqual(game.phase, DYING_ALLY)
        self.assertEqual(game.current, 3)
        game.step({"type": "play_rescue_peach"})
        self.assertEqual(game.players[0]["hp"], 1)
        self.assertTrue(game.players[0]["alive"])

    def test_random_hand_steal_history_is_private(self):
        game = Game(seed=6)
        game.current = 0
        game.phase = "play"
        game.active_uses = 0
        game.players[0]["hand"] = ["steal"]
        game.players[1]["hand"] = ["peach"]
        action = {"type": "use_steal", "target": 1, "choice": "random_hand"}
        self.assertIn(action, game.legal_actions())
        game.step(action)
        event = {"kind": "stolen_hand", "source": 0, "target": 1, "card": "peach"}
        self.assertIn(event, game.observe(0)["log"])
        self.assertIn(event, game.observe(1)["log"])
        self.assertFalse(any(e["kind"] == "stolen_hand" for e in game.observe(2)["log"]))
        public_log = game.observe(2)["log"]
        self.assertIn({"kind": "card_played", "seat": 0, "card": "steal"}, public_log)
        self.assertIn({"kind": "steal_attempt", "source": 0, "target": 1, "choice": "random_hand"}, public_log)
        self.assertFalse(any(e.get("card") == "peach" and e.get("kind") == "steal_attempt" for e in public_log))

    def test_seed_reproducibility_and_clone(self):
        a = Game(seed=123)
        b = Game(seed=123)
        self.assertEqual(a.run_random_game(), b.run_random_game())
        clone = a.clone()
        self.assertEqual(clone.full_state(), a.full_state())
        self.assertIsNot(clone.players, a.players)


    def test_discard_choices_are_multisets(self):
        game = Game(seed=5)
        game.current = 0
        game.phase = DISCARD
        game.players[0]["hp"] = 2
        game.players[0]["hand"] = ["kill", "kill", "dodge", "peach"]
        actions = game.legal_actions()
        self.assertTrue(actions)
        self.assertTrue(all(len(a["cards"]) == 2 for a in actions))
        self.assertEqual(len(actions), len({tuple(a["cards"]) for a in actions}))


if __name__ == "__main__":
    unittest.main(verbosity=2)




