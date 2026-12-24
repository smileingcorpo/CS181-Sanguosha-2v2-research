from copy import deepcopy
from dataclasses import asdict, replace
from types import SimpleNamespace
import math
import unittest

from sgs2v2.engine import Game
from sgs2v2.agents.probability.belief_fixed import BeliefGuidedFixedRuleAgent
from sgs2v2.agents.probability.physical_agent import PhysicalProbabilityAgent
from sgs2v2.agents.probability.tuned_fixed import DelayedScoreParams, TunableDelayedScorer, TunedProbabilityFixedAgent
from experiments.tuning.tune_delayed_fixed import (
    DEFAULT, gain_plan, delayed_plan, final_plan, rank, run_pair, summarize, seed_ranges)
from tests.engine.test_physical_cards import setup_game


class DelayedScoreTests(unittest.TestCase):
    def test_default_scores_equal_legacy_for_every_action(self):
        env=setup_game({0:["supply_shortage","indulgence","lightning","kill","dismantle"]})
        obs=env.observe(0)
        legacy=PhysicalProbabilityAgent(samples=8,seed=10,joint_aoe=True)
        legacy.choose_action(obs)
        scorer=TunableDelayedScorer(samples=8,seed=10,joint_aoe=True)
        for action in obs["legal_actions"]:
            self.assertAlmostEqual(legacy.score_physical_action(obs,action,legacy.last_card_beliefs,legacy.last_beliefs),
                scorer.score_physical_action(obs,action,legacy.last_card_beliefs,legacy.last_beliefs),places=12)

    def test_default_policy_is_legacy_over_complete_games(self):
        for seed in (61,62):
            env=Game(seed,ruleset="v0.3")
            old={s:BeliefGuidedFixedRuleAgent(4,seed+s) for s in range(4)}
            new={s:TunedProbabilityFixedAgent(samples=4,seed=seed+s) for s in range(4)}
            for _ in range(1000):
                if env.terminal:break
                obs=env.observe(env.current);seat=env.current
                a=old[seat].choose_action(obs);b=new[seat].choose_action(obs)
                self.assertEqual(a,b);env.step(a)
            self.assertTrue(env.terminal)

    def test_supply_original_threshold_and_gain_parameter(self):
        env=setup_game({0:["supply_shortage"]});obs=env.observe(0)
        action=next(a for a in obs["legal_actions"] if a["type"]=="use_supply_shortage")
        physical=SimpleNamespace(judgment_top={"club":.25})
        old=TunableDelayedScorer();new=TunableDelayedScorer(DelayedScoreParams(supply_gain=2.05))
        self.assertAlmostEqual(old.score_physical_action(obs,action,{},physical),-.0125)
        self.assertAlmostEqual(new.score_physical_action(obs,action,{},physical),.2875)

    def test_indulgence_and_lightning_parameters_are_local(self):
        env=setup_game({0:["indulgence","lightning"]});obs=env.observe(0)
        action=next(a for a in obs["legal_actions"] if a["type"]=="use_indulgence")
        physical=SimpleNamespace(judgment_top={"heart":.25})
        old=TunableDelayedScorer();new=TunableDelayedScorer(DelayedScoreParams(indulgence_gain=2.4,lightning_cost=1.25))
        self.assertAlmostEqual(new.score_physical_action(obs,action,{},physical)-old.score_physical_action(obs,action,{},physical),.3)
        self.assertEqual(new.card_value("lightning",obs),1.25)
        self.assertEqual(new.card_value("kill",obs),old.card_value("kill",obs))

    def test_no_overflow_keeps_original_cost(self):
        obs=setup_game({0:["supply_shortage","dodge"]}).observe(0)
        scorer=TunableDelayedScorer(DelayedScoreParams(supply_overflow=True))
        self.assertEqual(scorer.card_value("supply_shortage",obs),1.25)

    def test_overflow_marginal_cost_is_not_arbitrarily_zero(self):
        obs=setup_game({0:["supply_shortage","dodge","kill"]},hp={0:2}).observe(0)
        before=deepcopy(obs)
        scorer=TunableDelayedScorer(DelayedScoreParams(supply_overflow=True))
        # Kill is cheapest at 1.0 here. Playing supply saves that discard,
        # not the full 1.25 supply retention value.
        kill_cost=scorer.base_retention("kill",obs)
        self.assertAlmostEqual(scorer.card_value("supply_shortage",obs),1.25-kill_cost)
        self.assertEqual(obs,before)

    def test_overflow_supply_itself_would_be_discarded(self):
        obs=setup_game({0:["supply_shortage","draw2"]},hp={0:1}).observe(0)
        scorer=TunableDelayedScorer(DelayedScoreParams(supply_overflow=True))
        self.assertEqual(scorer.card_value("supply_shortage",obs),0.)
        self.assertEqual(scorer.card_value("draw2",obs),1.9)

    def test_absent_supply_does_not_get_hypothetical_discount(self):
        obs=setup_game({0:["dodge","kill"]},hp={0:1}).observe(0)
        scorer=TunableDelayedScorer(DelayedScoreParams(supply_overflow=True))
        self.assertEqual(scorer.card_value("supply_shortage",obs),1.25)

    def test_invalid_parameters_and_roundtrip(self):
        for value in (-1,float("nan"),float("inf"),True,"2"):
            with self.assertRaises(ValueError):DelayedScoreParams(supply_gain=value)
        with self.assertRaises(ValueError):DelayedScoreParams(supply_overflow=1)
        params=DelayedScoreParams(2.45,2.4,.25,True)
        self.assertEqual(DelayedScoreParams(**asdict(params)),params)


class ProtocolTests(unittest.TestCase):
    def test_factorial_control_parameters(self):
        gain=dict(DEFAULT,supply_gain=2.45);extended=dict(gain,supply_overflow=True,indulgence_gain=2.4)
        plan={g["id"]:g for g in final_plan(gain,extended)}
        self.assertIsNone(plan["fixed"]["params"])
        self.assertEqual(plan["original"]["params"],DEFAULT)
        self.assertEqual(plan["cost_only"]["params"],dict(DEFAULT,supply_overflow=True))
        self.assertEqual(plan["combined"]["params"],dict(gain,supply_overflow=True))
        self.assertEqual(plan["extended_vs_original"]["opponent"],DEFAULT)

    def test_screens_include_original_values(self):
        self.assertEqual(len(gain_plan()),5)
        self.assertIn(DEFAULT,[g["params"] for g in gain_plan()])
        combined=dict(DEFAULT,supply_overflow=True)
        self.assertEqual(len(delayed_plan(combined)),9)
        self.assertIn(combined,[g["params"] for g in delayed_plan(combined)])

    def test_selection_uses_win_rate_and_declared_tie_break(self):
        plan=gain_plan()
        records=[dict(group=g["id"],rows=[dict(score=1.),dict(score=0.)]) for g in plan]
        self.assertEqual(rank(records,plan)[0]["params"],DEFAULT)
        records[0]["rows"]=[dict(score=1.),dict(score=1.)]
        self.assertEqual(rank(records,plan)[0]["id"],plan[0]["id"])

    def test_disjoint_split_ranges(self):
        ranges=seed_ranges(dict(gain_pairs=100,delayed_pairs=80,validation_pairs=160,test_pairs=400))
        for i,(s,n) in enumerate(ranges):
            for t,m in ranges[i+1:]:self.assertFalse(s<t+m and t<s+n)

    def test_pair_and_summary_do_not_reverse_sides(self):
        plan=final_plan(DEFAULT,DEFAULT)
        g=next(g for g in plan if g["id"]=="fixed")
        record=run_pair((g,144,2))
        self.assertEqual(sum(r["score"] for r in record["rows"]),1.)
        report=summarize([record],[g],True)
        self.assertEqual(report["groups"][0]["win_rate"],.5)
        self.assertEqual(report["groups"][0]["wins"],1)


if __name__=="__main__":unittest.main()
