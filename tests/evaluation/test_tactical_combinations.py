from copy import deepcopy
from dataclasses import asdict
from itertools import product
import unittest

from experiments.tuning.screen_tactical_fixed import spec, rank, run_pair
from experiments.tuning.combine_tactical_fixed import (FACTORS, screen_plan,
    validation_plan, final_plan, interaction_report, signature, validate_spec, test_roles)
from sgs2v2.agents.probability.tuned_fixed import DelayedScoreParams
from sgs2v2.agents.probability.tactical_tuned_fixed import TacticalScoreParams


class CombinationProtocolTests(unittest.TestCase):
    def setUp(self):
        self.anchor=spec(asdict(DelayedScoreParams(2.45,2.4,1.25,True)))
        self.plan=screen_plan(self.anchor)

    def tied_records(self):
        return [dict(group=g["id"],seed=17,rows=[dict(score=1.),dict(score=0.)]) for g in self.plan]

    def test_full_factorial_and_focused_groups(self):
        self.assertEqual(len(self.plan),22)
        factorial=[g for g in self.plan if "bits" in g]
        self.assertEqual({tuple(g["bits"]) for g in factorial},set(product((0,1),repeat=4)))
        self.assertEqual(sum(g["changes"]==2 for g in factorial),6)
        self.assertEqual(sum(g["changes"]==3 for g in factorial),4)
        self.assertEqual(sum(g["changes"]==4 for g in factorial),1)
        signatures=[signature(g["params"]) for g in self.plan]
        self.assertEqual(len(signatures),len(set(signatures)))
        for g in self.plan:
            if g["params"] is not None:
                DelayedScoreParams(**g["params"]["delayed"])
                TacticalScoreParams(**g["params"]["tactical"])

    def test_factorial_uses_exact_previous_promising_values(self):
        for g in self.plan:
            if "bits" not in g:continue
            expected=deepcopy(self.anchor)
            for bit,(key,value) in zip(g["bits"],FACTORS.items()):
                if bit:expected["tactical"][key]=value
            self.assertEqual(g["params"],expected)

    def test_anchor_is_not_mutated(self):
        before=deepcopy(self.anchor)
        plan=screen_plan(self.anchor)
        plan[-1]["params"]["tactical"]["kill_damage"]=9
        self.assertEqual(before,self.anchor)

    def test_invalid_anchor_rejected(self):
        anchor=deepcopy(self.anchor)
        anchor["tactical"]["kill_damage"]=2.5
        with self.assertRaises(ValueError):validate_spec(anchor)

    def test_combinations_admitted_even_if_all_tied(self):
        records=self.tied_records()
        validation=validation_plan(records,self.plan,self.anchor)
        self.assertEqual(len(validation),6)
        self.assertEqual(sum(g.get("changes",0)>=2 for g in validation),3)
        self.assertEqual(sum(g.get("changes")==1 for g in validation),1)
        self.assertEqual(rank(records,[g for g in self.plan if g["params"] is not None],self.anchor)[0]["id"],"anchor")

    def test_final_has_no_duplicate_parameter_or_identical_policy_pairs(self):
        records=self.tied_records()
        validation=validation_plan(records,self.plan,self.anchor)
        mapped=[dict(r,group=g["id"]) for r,g in zip(records,validation)]
        ranked=rank(mapped,validation,self.anchor)
        plan=final_plan(self.anchor,ranked)
        keys=[(signature(g["params"]),signature(g["opponent"])) for g in plan]
        self.assertEqual(len(keys),len(set(keys)))
        self.assertEqual(len(plan),6)
        for g in plan:self.assertNotEqual(signature(g["params"]),signature(g["opponent"]))
        self.assertEqual(sum(g["opponent"] is not None for g in plan),1)
        roles=test_roles(self.anchor,ranked)
        self.assertEqual(roles["selected_id"],"anchor")
        self.assertTrue(roles["best_combined_id"].startswith("combo_"))

    def test_known_interaction_and_nonadditivity(self):
        records=[]
        for g in self.plan:
            if "bits" not in g:continue
            a,b,c,d=g["bits"]
            records.append(dict(group=g["id"],seed=17,
                                rows=[dict(score=float(a and b))]*2))
        report=interaction_report(records,self.plan)
        for effect in report["pairwise"]:
            expected=1. if effect["factors"]==list(FACTORS)[:2] else 0.
            self.assertAlmostEqual(effect["interaction"],expected)
        self.assertEqual(report["all_four_beyond_sum_of_singles"]["difference"],1.)

    def test_combined_agent_pair_runs_legally(self):
        g=next(g for g in self.plan if g["id"]=="all_response_risk")
        r=run_pair((g,703,2))
        self.assertEqual([x["candidate_team"] for x in r["rows"]],[0,1])
        self.assertTrue(all(x["score"] in (0.,.5,1.) for x in r["rows"]))


if __name__=="__main__":unittest.main()
