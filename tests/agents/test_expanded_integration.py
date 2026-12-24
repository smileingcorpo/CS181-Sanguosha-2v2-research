import unittest
from collections import Counter
from sgs2v2.engine import Game, EXPANDED_CARD_COUNTS
from sgs2v2.agents.probability.agent import HeuristicAgent
from sgs2v2.agents.probability.physical_agent import PhysicalProbabilityAgent
from sgs2v2.agents.search.agent import BeliefSearchAgent
from sgs2v2.agents.mcts.agent import InformationSetMCTSAgent
from sgs2v2.agents.rollout.budgeted import BudgetedFlatRolloutAgent
from sgs2v2.agents.rollout.agent import BeliefRolloutAgent
from tests.engine.test_expanded_cards import position
from viewer import server


class ExpandedIntegrationTests(unittest.TestCase):
    def test_physical_probability_agent_uses_legal_v03_action(self):
        game = Game(872, ruleset='v0.3')
        agent = PhysicalProbabilityAgent(samples=16, seed=5)
        action = agent.choose_action(game.observe(game.current))
        self.assertIn(action, game.legal_actions())
        self.assertEqual(agent.last_beliefs.samples, 16)
        self.assertIn('lightning_hit', agent.last_beliefs.judgment_top)

    def test_search_and_simulators_on_new_decision_phases(self):
        games=[]
        g=position({0:["duel","weapon"],1:["kill"]})
        g.step({"type":"use_duel","target":1});games.append(g)
        g=position({0:["amazing_grace","weapon"]})
        g.step({"type":"use_amazing_grace"});games.append(g)
        g=position({0:["archery_attack","weapon"],1:["dodge"]})
        g.step({"type":"use_archery_attack"});games.append(g)
        g=position({0:["savage_assault","weapon"],2:["peach"]},hp={1:1})
        g.step({"type":"use_savage_assault"});games.append(g)
        for g in games:
            obs=g.observe(g.current)
            for mode in ("deck_prior","state_only","history_plus_state"):
                self.assertIn(HeuristicAgent(inference_mode=mode).choose_action(obs),g.legal_actions())
            for agent in (BeliefSearchAgent(depth=1,samples=1),InformationSetMCTSAgent(budget=32,horizon=8),
                          BudgetedFlatRolloutAgent(budget=32,horizon=8)):
                self.assertIn(agent.choose_action(obs),g.legal_actions())
            self.assertIn(BeliefRolloutAgent(samples=1).choose_action(g),g.legal_actions())
            self.assertEqual(g.card_conservation(),Counter(EXPANDED_CARD_COUNTS))

    def test_viewer_does_not_label_failed_judgment_as_passed(self):
        event = {'kind': 'judgment', 'seat': 0, 'delayed_card': 'indulgence',
                 'judgment_card_info': {'suit': 'club', 'rank': 5},
                 'hit': False, 'passed': False}
        self.assertIn('(failed)', server.resolution_text(event))
        event['passed'] = True
        self.assertIn('(passed)', server.resolution_text(event))
        event.update(delayed_card='lightning', passed=False, hit=True)
        self.assertIn('(hit)', server.resolution_text(event))

    def test_viewer_versions_and_resolution_details(self):
        server.start_game({"seed":12,"ruleset":"v0.2","team0":{"kind":"random"},"team1":{"kind":"random"}})
        self.assertEqual(server.snapshot()["card_total"],73)
        phases=set()
        for _ in range(1000):
            g=server.STATE["game"]
            if g.terminal:break
            phases.add(g.phase)
            server.step_game()
            snap=server.snapshot()
            self.assertIn("public_pool",snap)
            self.assertIn("resolution_events",snap["last_decision"]["details"])
        self.assertTrue(g.terminal)
        server.start_game({"seed":12,"ruleset":"v0.1"})
        self.assertEqual(server.snapshot()["card_total"],64)
        self.assertEqual(server.snapshot()["ruleset"],"v0.1")
        server.start_game({"seed":12,"ruleset":"v0.3","team0":{"kind":"fixed"},"team1":{"kind":"random"}})
        snap=server.snapshot()
        self.assertEqual(snap["card_total"],79)
        for _ in range(300):
            if server.STATE['game'].terminal:break
            server.step_game()
            self.assertIn('judgment_area',server.snapshot()['players'][0])
        self.assertTrue(server.STATE['game'].terminal)


if __name__=="__main__":unittest.main()
