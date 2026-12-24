from copy import deepcopy
from dataclasses import asdict, replace
from types import SimpleNamespace
import unittest

from sgs2v2.engine import Game
from sgs2v2.agents.probability.tuned_fixed import DelayedScoreParams, TunedProbabilityFixedAgent, TunableDelayedScorer
from sgs2v2.agents.probability.tactical_tuned_fixed import TacticalScoreParams, TacticalTunableScorer, TacticalTunedFixedAgent
from experiments.tuning.screen_tactical_fixed import (DEFAULT, GRID, spec, screen_plan,
    validation_plan, final_plan, rank, run_pair, summarize)
from tests.engine.test_physical_cards import setup_game


class TacticalScorerTests(unittest.TestCase):
    def test_defaults_equal_old_scores(self):
        for hp in (1, 4):
            obs = setup_game({0:["kill", "duel", "savage_assault", "archery_attack",
                                   "supply_shortage", "indulgence", "lightning"]}, hp={1:hp}).observe(0)
            old = TunableDelayedScorer(samples=8, seed=3, joint_aoe=True)
            old.choose_action(obs)
            new = TacticalTunableScorer(samples=8, seed=3, joint_aoe=True)
            before = deepcopy(obs)
            for a in obs["legal_actions"]:
                self.assertAlmostEqual(old.score_physical_action(obs,a,old.last_card_beliefs,old.last_beliefs),
                    new.score_physical_action(obs,a,old.last_card_beliefs,old.last_beliefs), places=12)
            self.assertEqual(obs, before)

    def test_default_policy_matches_old_complete_games(self):
        delayed = DelayedScoreParams(2.45, 2.4, 1.25, True)
        for seed in (103, 104):
            env = Game(seed, ruleset="v0.3")
            old = {s:TunedProbabilityFixedAgent(delayed,4,seed+s) for s in range(4)}
            new = {s:TacticalTunedFixedAgent(delayed,samples=4,seed=seed+s) for s in range(4)}
            for _ in range(1000):
                if env.terminal:
                    break
                obs = env.observe(env.current)
                a = old[env.current].choose_action(obs)
                b = new[env.current].choose_action(obs)
                self.assertEqual(a,b)
                env.step(a)
            self.assertTrue(env.terminal)

    def test_cost_parameters(self):
        obs = setup_game({0:["duel"]}).observe(0)
        scorer = TacticalTunableScorer(tactical_params=TacticalScoreParams(duel_cost=.6, aoe_cost=.8))
        self.assertEqual(scorer.card_value("duel",obs),.6)
        self.assertEqual(scorer.card_value("savage_assault",obs),.8)
        self.assertEqual(scorer.card_value("archery_attack",obs),.8)
        self.assertEqual(scorer.card_value("indulgence",obs),1.35)

    def test_delayed_pressure_formula(self):
        obs = setup_game({0:["indulgence"]},hp={1:2}).observe(0)
        a = next(a for a in obs["legal_actions"] if a["type"]=="use_indulgence" and a["target"]==1)
        physical = SimpleNamespace(judgment_top={"heart":.25})
        old = TacticalTunableScorer()
        new = TacticalTunableScorer(tactical_params=TacticalScoreParams(delayed_low_hp=.24))
        self.assertAlmostEqual(new.score_physical_action(obs,a,{},physical)-old.score_physical_action(obs,a,{},physical),.18)

    def test_duel_self_risk_penalty(self):
        obs = setup_game({0:["duel", "kill"]},hp={0:2}).observe(0)
        a = next(a for a in obs["legal_actions"] if a["type"]=="use_duel" and a["target"]==1)
        physical = SimpleNamespace(duel_source_win={1:.4})
        old = TacticalTunableScorer()
        new = TacticalTunableScorer(tactical_params=TacticalScoreParams(duel_self_risk=1.5))
        difference = new.score_physical_action(obs,a,{},physical)-old.score_physical_action(obs,a,{},physical)
        self.assertAlmostEqual(difference,-.5*.6*(2+2.8*.5))

    def test_kill_response_probability_delta_including_rescue(self):
        for hp in (1,4):
            obs = setup_game({0:["kill"]},hp={1:hp}).observe(0)
            a = next(a for a in obs["legal_actions"] if a["type"]=="use_kill" and a["target"]==1)
            physical = SimpleNamespace(team_rescue={1:.6})
            beliefs = {1:{"dodge":.75,"peach":.2},2:{"peach":.5}}
            old = TacticalTunableScorer()
            new = TacticalTunableScorer(tactical_params=TacticalScoreParams(response_propensity=1.))
            finish = 3*.4 if hp==1 else 0.
            rescue_resource = .55*.6 if hp==1 else 0.
            expected = .08*.75*(.95-(2+2.8*(4-hp)/4)-finish-rescue_resource)
            self.assertAlmostEqual(new.score_physical_action(obs,a,beliefs,physical)-
                                   old.score_physical_action(obs,a,beliefs,physical),expected)

    def test_aoe_conditional_response_and_team_sign(self):
        obs = setup_game({0:["archery_attack"]}).observe(0)
        a = next(a for a in obs["legal_actions"] if a["type"]=="use_archery_attack")
        # Both enemies hold a Dodge; the ally has none. At q=1, no enemy HP damage.
        hands = {p["seat"]:({"dodge":1} if p["team"]!=obs["team"] else {}) for p in obs["players"]}
        physical = SimpleNamespace(hand_samples=[hands])
        scorer = TacticalTunableScorer(tactical_params=TacticalScoreParams(response_propensity=1.),joint_aoe=True)
        self.assertAlmostEqual(scorer.score_physical_action(obs,a,{},physical),2*.95-2.-1.2)

    def test_invalid_parameters(self):
        for key in DEFAULT:
            for value in (-1,float("nan"),float("inf"),True,"2"):
                with self.assertRaises(ValueError):TacticalScoreParams(**{key:value})
        with self.assertRaises(ValueError):TacticalScoreParams(response_propensity=1.01)
        p = TacticalScoreParams(response_propensity=1.,duel_self_risk=1.5)
        self.assertEqual(TacticalScoreParams(**asdict(p)),p)


class TacticalProtocolTests(unittest.TestCase):
    def setUp(self):
        self.anchor = spec(asdict(DelayedScoreParams(2.45,2.4,1.25,True)))

    def test_every_single_variant_changes_exactly_one_field(self):
        plan = screen_plan(self.anchor)
        self.assertEqual(len(plan),20)
        self.assertEqual(sum(map(len,GRID.values())),17)
        for g in plan[3:]:
            self.assertEqual(g["params"]["delayed"],self.anchor["delayed"])
            changed = [k for k in DEFAULT if g["params"]["tactical"][k]!=DEFAULT[k]]
            self.assertEqual(changed,[g["field"]])

    def test_validation_is_deduplicated_and_ties_keep_anchor(self):
        plan = screen_plan(self.anchor)
        records = [dict(group=g["id"],rows=[dict(score=1.),dict(score=0.)]) for g in plan]
        validation = validation_plan(records,plan,self.anchor)
        self.assertLessEqual(len(validation),7)
        signatures = [str(g["params"]) for g in validation]
        self.assertEqual(len(signatures),len(set(signatures)))
        self.assertEqual(rank(records,[g for g in plan if g["id"]!="fixed"],self.anchor)[0]["id"],"anchor")
        joint = next((g for g in validation if g["id"]=="joint"),None)
        self.assertIsNone(joint)  # all tied: the joint would duplicate the anchor

    def test_joint_combines_only_strict_screen_improvements(self):
        plan = screen_plan(self.anchor)
        records = [dict(group=g["id"],rows=[dict(score=1.),dict(score=0.)]) for g in plan]
        for record in records:
            if record["group"] in ("duel_cost_0.6","aoe_cost_0.8"):
                record["rows"]=[dict(score=1.),dict(score=1.)]
        joint = next(g for g in validation_plan(records,plan,self.anchor) if g["id"]=="joint")
        self.assertEqual(joint["params"]["tactical"]["duel_cost"],.6)
        self.assertEqual(joint["params"]["tactical"]["aoe_cost"],.8)
        self.assertEqual(joint["params"]["tactical"]["response_propensity"],.92)

    def test_final_opponents_and_pair_pipeline(self):
        plan = final_plan(self.anchor,self.anchor)
        self.assertEqual(len(plan),6)
        self.assertEqual(plan[-1]["opponent"],self.anchor)
        record = run_pair((plan[0],131,2))
        self.assertEqual(sum(r["score"] for r in record["rows"]),1.)
        report = summarize([record],[plan[0]],True)
        self.assertEqual(report["groups"][0]["win_rate"],.5)
        self.assertEqual(report["groups"][0]["games"],2)


if __name__=="__main__":
    unittest.main()
