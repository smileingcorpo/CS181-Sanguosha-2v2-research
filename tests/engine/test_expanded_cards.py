"""Rules, accounting and decision-state reconstruction for all five v0.2 cards."""
import unittest
from collections import Counter
from sgs2v2.engine import Game, CARD_COUNTS, EXPANDED_CARD_COUNTS, PLAY
from sgs2v2.agents.probability.agent import HeuristicAgent, visible_unseen_counts
from sgs2v2.agents.search.agent import complete_observation
from sgs2v2.inference.belief_sampling import sample_hidden_hands
from sgs2v2.inference.private_card_knowledge import known_cards_by_seat


def position(hands, hp=None, dead=()):
    g = Game(41, ruleset="v0.2")
    remaining = Counter(EXPANDED_CARD_COUNTS)
    for p in g.players:
        seat = p["seat"]
        p["hand"] = list(hands.get(seat, []))
        p["hp"] = (hp or {}).get(seat, 4)
        p["alive"] = seat not in dead
        if seat in dead:
            p["hp"], p["hand"] = 0, []
        p["equipment"] = dict.fromkeys(p["equipment"])
        remaining.subtract(p["hand"])
    assert all(n >= 0 for n in remaining.values())
    g.deck = list(remaining.elements())
    g.discard_pile, g.resolving, g.public_pool, g.log = [], [], [], []
    g.current, g.phase, g.turn_count = 0, PLAY, 1
    g.active_uses, g.kills_used = 0, 0
    g.effect, g.pending, g.terminal, g.winner = None, None, False, None
    return g


class ExpandedCardsTests(unittest.TestCase):
    def accounted(self, g):
        self.assertEqual(g.card_conservation(), Counter(EXPANDED_CARD_COUNTS))

    def reconstruct(self, g):
        self.accounted(g)
        if g.terminal:
            return
        obs = g.observe(g.current)
        known = known_cards_by_seat(obs["log"], g.current)
        sizes = {p["seat"]: p["hand_count"] for p in obs["players"] if p["alive"] and p["seat"] != g.current}
        allocations = sample_hidden_hands(visible_unseen_counts(obs), sizes, known, samples=1, seed=7)
        sim = complete_observation(obs, allocations[0], 9)
        self.assertEqual(sim.legal_actions(), g.legal_actions())
        self.assertEqual(sim.effect, g.effect)
        self.assertEqual(sim.public_pool, g.public_pool)
        self.accounted(sim)
        for p in obs["players"]:
            if p["seat"] != g.current:
                self.assertIsNone(p["hand"])
        sim.step(sim.legal_actions()[0])
        self.accounted(sim)

    def test_legacy_and_expanded_are_separate(self):
        old, new = Game(12), Game(12, ruleset="v0.2")
        self.assertEqual(old.card_conservation(), Counter(CARD_COUNTS))
        self.accounted(new)
        self.assertEqual(sum(new.card_counts.values()), 73)
        with self.assertRaises(ValueError):
            Game(1, ruleset="bad")

    def test_duel_alternates_response_without_active_limits(self):
        g = position({0:["duel","kill","weapon"],1:["kill","kill"]})
        g.step({"type":"use_duel","target":1})
        self.reconstruct(g)
        g.step({"type":"play_response_kill"})
        self.assertEqual(g.current,0)
        g.step({"type":"play_response_kill"})
        self.assertEqual(g.current,1)
        g.step({"type":"pass"})
        self.assertEqual(g.players[1]["hp"],3)
        self.assertEqual((g.current,g.phase,g.kills_used,g.active_uses),(0,PLAY,0,1))
        self.accounted(g)

    def test_duel_has_no_distance_limit_and_enemy_targets_only(self):
        g = position({0:["duel","weapon"]})
        self.assertIn({"type":"use_duel","target":2},g.legal_actions())
        self.assertNotIn({"type":"use_duel","target":3},g.legal_actions())
        g.step({"type":"use_duel","target":2})
        self.assertEqual(g.players[2]["hp"],3)
        self.accounted(g)

    def test_savage_includes_ally_and_continues_after_rescue(self):
        g=position({0:["savage_assault","weapon"],1:["peach"],2:["kill"],3:["kill"]},hp={1:1})
        g.step({"type":"use_savage_assault"})
        self.assertEqual(g.phase,"dying_self")
        self.assertEqual(g.resolving,["savage_assault"])
        self.reconstruct(g)
        g.step({"type":"play_rescue_peach"})
        self.assertEqual((g.current,g.phase),(2,"respond_kill"))
        self.assertEqual(g.resolving,["savage_assault"])
        g.step({"type":"play_response_kill"})
        self.assertEqual(g.current,3)
        g.step({"type":"pass"})
        self.assertEqual(g.players[3]["hp"],3)
        self.assertEqual(g.current,0)
        self.accounted(g)

    def test_ally_rescue_continues_and_does_not_clear_source_card(self):
        g=position({0:["archery_attack","weapon"],2:["peach"],3:["dodge"]},hp={1:1})
        g.step({"type":"use_archery_attack"})
        self.assertEqual((g.current,g.phase),(2,"dying_ally"))
        self.reconstruct(g)
        g.step({"type":"play_rescue_peach"})
        self.assertEqual((g.current,g.phase),(3,"respond_dodge"))
        self.assertEqual(g.players[2]["hp"],3)
        g.step({"type":"play_dodge"})
        self.assertEqual(g.players[3]["hp"],4)
        self.accounted(g)

    def test_aoe_death_and_immediate_victory(self):
        g=position({0:["savage_assault","weapon"],3:["kill"]},hp={1:1},dead=(2,))
        g.step({"type":"use_savage_assault"})
        self.assertTrue(g.terminal)
        self.assertEqual(g.winner,0)
        self.assertEqual(g.players[3]["hp"],4)
        self.assertEqual(g.players[3]["hand"],["kill"])
        self.assertFalse(g.resolving)
        self.assertIsNone(g.effect)
        self.accounted(g)

    def test_dead_duel_user_does_not_resume_play(self):
        g=position({0:["duel"],1:["kill"]},hp={0:1})
        g.step({"type":"use_duel","target":1})
        g.step({"type":"play_response_kill"})
        self.assertFalse(g.players[0]["alive"])
        self.assertNotEqual(g.current,0)
        self.assertEqual(g.turn_count,2)
        self.accounted(g)

    def test_salvation_heals_both_teams_with_cap(self):
        g=position({0:["god_salvation","weapon"]},hp={0:2,1:3,2:4,3:1})
        g.step({"type":"use_god_salvation"})
        self.assertEqual([p["hp"] for p in g.players],[3,4,4,2])
        self.assertEqual(g.active_uses,1)
        self.accounted(g)

    def test_grace_public_draft_duplicates_and_known_cards(self):
        g=position({0:["amazing_grace","weapon"]})
        # pop order: kill, kill, peach, dodge
        for c in ("dodge","peach","kill","kill"):
            g.deck.remove(c)
            g.deck.append(c)
        g.step({"type":"use_amazing_grace"})
        self.assertEqual(g.current,0)
        self.assertEqual(g.public_pool.count("kill"),2)
        self.assertEqual(sum(a.get("card")=="kill" for a in g.legal_actions()),1)
        self.reconstruct(g)
        g.step({"type":"choose_grace","card":"peach"})
        for card in ("kill","kill","dodge"):
            self.reconstruct(g)
            g.step({"type":"choose_grace","card":card})
        self.assertFalse(g.public_pool)
        known=known_cards_by_seat(g.observe(0)["log"],0)
        self.assertEqual(known[1],{"kill":1})
        self.assertEqual(known[2],{"kill":1})
        self.assertEqual(known[3],{"dodge":1})
        self.accounted(g)

    def test_grace_deck_shortage_and_reshuffle_excludes_resolving(self):
        g=position({0:["amazing_grace","weapon"]})
        g.discard_pile=g.deck[:-1];g.deck=g.deck[-1:]
        g.step({"type":"use_amazing_grace"})
        self.assertEqual(len(g.public_pool),4)
        self.assertNotIn("amazing_grace",g.discard_pile)
        self.reconstruct(g)
        # Scarcity: all remaining cards occupy a hand, not the discard pile.
        g=position({0:["amazing_grace","weapon"]})
        g.players[3]["hand"].extend(g.deck[:-2]);g.deck=g.deck[-2:]
        g.step({"type":"use_amazing_grace"})
        for _ in range(2):
            g.step(g.legal_actions()[0])
        self.assertIsNone(g.effect)
        self.accounted(g)

    def test_active_use_cap_and_response_at_cap(self):
        g=position({0:["duel","kill","weapon"],1:["kill"]})
        g.active_uses=9
        g.step({"type":"use_duel","target":1})
        g.step({"type":"play_response_kill"})
        self.assertEqual(g.active_uses,10)
        self.assertIn({"type":"play_response_kill"},g.legal_actions())
        g.step({"type":"play_response_kill"})
        self.assertNotEqual(g.current,0)
        self.accounted(g)

    def test_random_games_and_worlds_at_every_phase(self):
        seen=set()
        for seed in range(12):
            g=Game(seed,ruleset="v0.2")
            agent=HeuristicAgent(inference_mode="history_plus_state")
            steps=0
            while not g.terminal:
                if g.phase not in seen:
                    seen.add(g.phase)
                    self.reconstruct(g)
                action=agent.choose_action(g.observe(g.current)) if seed%2 else g.policy_rng.choice(g.legal_actions())
                g.step(action)
                self.accounted(g)
                steps+=1
                self.assertLess(steps,10000)
        self.assertTrue({"play","discard","respond_dodge","respond_kill","choose_grace","dying_self","dying_ally"} <= seen)


if __name__=="__main__":
    unittest.main()
