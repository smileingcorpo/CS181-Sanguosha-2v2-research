"""Semantic tests for depth-limited adversarial belief search."""
from collections import Counter
from copy import deepcopy
import math
import unittest
from unittest.mock import patch

from sgs2v2.inference.belief_sampling import sample_hidden_hands
from sgs2v2.agents.search.agent import (
    BeliefSearchAgent, MAPFixedRuleAgent, MAPMinimaxAgent, MAPRuleAgent, SearchStats,
    complete_observation, evaluate_state, map_world_from_observation,
)
from sgs2v2.engine import Game
from sgs2v2.agents.probability.agent import visible_unseen_counts
from sgs2v2.inference.private_card_knowledge import known_cards_by_seat


class Toy:
    def __init__(self, tree):
        self.tree = tree
        self.players = [{"team": 0}, {"team": 1}]
        self.log = []
        self.refresh()

    def refresh(self):
        self.terminal = isinstance(self.tree, (int, float))
        self.current = 0 if self.terminal else self.tree[0]

    def legal_actions(self):
        return list(range(len(self.tree[1])))

    def clone(self):
        return deepcopy(self)

    def step(self, action):
        self.tree = self.tree[1][action]
        self.refresh()


class BeliefSearchTests(unittest.TestCase):
    def test_consecutive_team_nodes_maximize_and_enemy_minimizes(self):
        # Team0 can get .8 or .2 from its node; team1 can force -.4 at its node.
        tree = Toy((0, [(0, [.8, .2]), (1, [.9, -.4])]))
        agent = BeliefSearchAgent(depth=3, samples=1)
        with patch("sgs2v2.agents.search.agent.evaluate_state", side_effect=lambda g, *_: g.tree):
            stats = SearchStats()
            self.assertEqual(agent._minimax(tree, 3, 0, -math.inf, math.inf, stats), .8)
            self.assertGreater(stats.cutoffs, 0)
            enemy = Toy((1, [.9, -.4]))
            self.assertEqual(agent._minimax(enemy, 1, 0, -math.inf, math.inf, SearchStats()), -.4)

    def test_depth_is_decision_edges_and_does_not_extend_past_limit(self):
        tree = Toy((0, [(1, [.8, .2]), (1, [.9, -.4])]))
        agent = BeliefSearchAgent(depth=1)
        with patch("sgs2v2.agents.search.agent.evaluate_state", return_value=.125):
            stats = SearchStats()
            self.assertEqual(agent._minimax(tree, 0, 0, -math.inf, math.inf, stats), .125)
            self.assertEqual(stats.edges, 0)
            self.assertEqual(stats.leaves, 1)

    def test_alpha_beta_matches_unpruned_recursion_on_engine(self):
        def exhaustive(game, remaining, team):
            if game.terminal or remaining == 0:
                return evaluate_state(game, team)
            values = []
            for action in game.legal_actions():
                child = game.clone()
                child.step(action)
                values.append(exhaustive(child, remaining - 1, team))
            return (max if game.players[game.current]["team"] == team else min)(values)
        for seed in (6, 18):
            game = Game(seed)
            agent = BeliefSearchAgent(depth=3, samples=1)
            self.assertAlmostEqual(agent._minimax(game, 3, 0, -math.inf, math.inf, SearchStats()),
                                   exhaustive(game, 3, 0))

    def test_legal_repeatable_no_mutation_and_no_true_hidden_state_input(self):
        game = Game(41)
        before = game.full_state()
        obs = game.observe(game.current)
        one = BeliefSearchAgent(depth=2, samples=2, seed=9)
        two = BeliefSearchAgent(depth=2, samples=2, seed=9)
        action = one.choose_action(obs)
        self.assertEqual(action, two.choose_action(deepcopy(obs)))
        self.assertEqual(one.last_scores, two.last_scores)
        self.assertIn(action, obs["legal_actions"])
        self.assertEqual(before, game.full_state())
        self.assertEqual(one.last_stats.max_depth_reached, 2)
        # Reallocate actual hidden cards and RNG while preserving the observation.
        game.players[1]["hand"][0], game.deck[0] = game.deck[0], game.players[1]["hand"][0]
        game.rng.seed(99999)
        self.assertEqual(obs, game.observe(game.current))
        three = BeliefSearchAgent(depth=2, samples=2, seed=9)
        self.assertEqual(action, three.choose_action(game.observe(game.current)))
        self.assertEqual(one.last_scores, three.last_scores)

    def test_reconstruction_across_phases_preserves_cards_and_root_observation(self):
        phases = set()
        for seed in (17, 41, 82):
            game = Game(seed)
            while not game.terminal:
                obs = game.observe(game.current)
                phases.add(obs["phase"])
                sizes = {p["seat"]: p["hand_count"] for p in obs["players"]
                         if p["alive"] and p["seat"] != game.current}
                hands = sample_hidden_hands(visible_unseen_counts(obs), sizes,
                         known_cards_by_seat(obs["log"], game.current), samples=1, seed=5)[0]
                sim = complete_observation(obs, hands, 7)
                self.assertEqual(game.card_conservation(), sim.card_conservation())
                self.assertEqual(game.legal_actions(), sim.legal_actions())
                self.assertEqual(sim.pending, game.pending)
                for action in sim.legal_actions():
                    branch = sim.clone()
                    branch.step(action)
                    self.assertEqual(branch.card_conservation(), game.card_conservation())
                game.step(game.policy_rng.choice(game.legal_actions()))
        self.assertTrue({"play", "discard", "respond_dodge"}.issubset(phases))

    def test_map_agents_are_legal_reproducible_and_observation_only(self):
        game = Game(410, ruleset="v0.3")
        obs = game.observe(game.current)
        inferred = map_world_from_observation(obs)
        self.assertEqual(inferred.card_conservation(), game.card_conservation())
        for agent_factory in (MAPRuleAgent,
                              lambda: MAPFixedRuleAgent(horizon=12),
                              lambda: MAPMinimaxAgent(depth=2, evaluator="material_judgment")):
            first, second = agent_factory(), agent_factory()
            action = first.choose_action(obs)
            self.assertIn(action, obs["legal_actions"])
            self.assertEqual(action, second.choose_action(deepcopy(obs)))
            self.assertEqual(first.last_scores, second.last_scores)
            if isinstance(first, MAPFixedRuleAgent):
                self.assertEqual(len(first.last_rollout_decisions), len(obs["legal_actions"]))
                self.assertTrue(all(1 <= n <= first.horizon for n in first.last_rollout_decisions))
        # Reassign hidden cards without changing the observer's information.
        if game.players[1]["hand"] and game.deck:
            game.players[1]["hand"][0], game.deck[0] = game.deck[0], game.players[1]["hand"][0]
            self.assertEqual(obs, game.observe(game.current))
            a = MAPRuleAgent(); b = MAPRuleAgent()
            self.assertEqual(a.choose_action(obs), b.choose_action(game.observe(game.current)))
            self.assertEqual(a.last_scores, b.last_scores)
            a = MAPFixedRuleAgent(horizon=12); b = MAPFixedRuleAgent(horizon=12)
            self.assertEqual(a.choose_action(obs), b.choose_action(game.observe(game.current)))
            self.assertEqual(a.last_scores, b.last_scores)

    def test_map_fixed_rollout_validates_horizon_and_uses_legal_root_action(self):
        with self.assertRaises(ValueError):
            MAPFixedRuleAgent(horizon=0)
        game = Game(410, ruleset="v0.3")
        obs = game.observe(game.current)
        agent = MAPFixedRuleAgent(horizon=4)
        self.assertIn(agent.choose_action(obs), obs["legal_actions"])
        self.assertTrue(all(row["rollout_decisions"] <= 4 for row in agent.last_scores))

    def test_value_sign_terminal_and_nonterminal_bounds(self):
        game = Game(19)
        self.assertAlmostEqual(evaluate_state(game, 0), -evaluate_state(game, 1))
        self.assertLess(abs(evaluate_state(game, 0)), .95)
        game.terminal, game.winner = True, 1
        self.assertEqual(evaluate_state(game, 1), 1.)
        self.assertEqual(evaluate_state(game, 0), -1.)
        game.winner = None
        self.assertEqual(evaluate_state(game, 0), 0.)

    def test_evaluators_are_distinct_and_antisymmetric(self):
        game = Game(19)
        game.players[0]["hp"] = 1
        # Test the formulas, not an actual game transition.
        game.players[0]["hand"] = ["peach", "dodge", "kill"]
        values = [evaluate_state(game, 0, kind) for kind in ("hp_only", "material", "tactical")]
        self.assertEqual(len(set(values)), 3)
        for kind in ("hp_only", "material", "tactical"):
            self.assertAlmostEqual(evaluate_state(game, 0, kind), -evaluate_state(game, 1, kind))

    def test_material_evaluator_counts_duplicates_and_type_variant_preserves_legacy(self):
        for ruleset in ("v0.1", "v0.3"):
            game = Game(19, ruleset=ruleset)
            card = "kill" if ruleset != "v0.3" else next(c for c in game.physical_inventory if c.kind == "kill")
            game.players[0]["hand"] = [card]
            one_count = evaluate_state(game, 0, "material")
            one_type = evaluate_state(game, 0, "material_type")
            game.players[0]["hand"] = [card, card, card]
            three_count = evaluate_state(game, 0, "material")
            three_type = evaluate_state(game, 0, "material_type")
            self.assertGreater(three_count, one_count)
            self.assertEqual(three_type, one_type)

    def test_bad_parameters(self):
        for kwargs in ({"depth": 0}, {"samples": 0}, {"depth": 1.5}):
            with self.assertRaises(ValueError):
                BeliefSearchAgent(**kwargs)


if __name__ == "__main__":
    unittest.main()
