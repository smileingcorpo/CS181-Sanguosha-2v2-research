from copy import deepcopy
from unittest.mock import patch
import unittest

from sgs2v2.agents.probability.fixed_ablation import ProbabilityFixedAblation
from sgs2v2.agents.probability.belief_fixed import BeliefGuidedFixedRuleAgent
from sgs2v2.agents.baselines.fixed import FixedRuleAgent
from sgs2v2.engine import Game
from experiments.evaluation.probability_fixed_diagnosis import (
    continue_fixed, selected_states, match_pair, diagnose_game, summarize, ci)
from tests.engine.test_physical_cards import setup_game


def toy_observation():
    players=[]
    for seat in range(4):
        players.append(dict(seat=seat, team=int(seat in (1,2)), hp=1 if seat==1 else 4,
            alive=True, hand=["kill"] if seat==0 else None, hand_count=1,
            equipment=dict(weapon=None,offensive_horse=None,defensive_horse=None),judgment_area=[]))
    return dict(ruleset="v0.3", phase="play", viewer=0, players=players,
                legal_actions=[dict(type="use_kill",target=1),dict(type="use_kill",target=2),dict(type="end_play")])


class OverrideTests(unittest.TestCase):
    def choose(self, mode, scores):
        obs=toy_observation();before=deepcopy(obs)
        policy=ProbabilityFixedAblation(mode,4,91)
        def scorer(obs,action,*args):
            return scores[action.get("target",-1)]
        with patch("sgs2v2.agents.probability.fixed_ablation.sample_physical_beliefs",return_value=object()), \
             patch("sgs2v2.agents.probability.fixed_ablation.observe_beliefs",return_value={}), \
             patch.object(policy.scorer,"score_physical_action",side_effect=scorer):
            action=policy.choose_action(obs)
        self.assertEqual(obs,before)
        self.assertIn(action,obs["legal_actions"])
        return action,policy

    def test_target_changes_target_but_never_skips_even_if_negative(self):
        action,p=self.choose("target_only",{1:-3.,2:-1.})
        self.assertEqual(action,dict(type="use_kill",target=2))
        self.assertEqual(p.last_trace["rejected_types"],[])

    def test_gate_judges_fixed_target_not_best_target(self):
        action,p=self.choose("gate_only",{1:-1.,2:3.})
        self.assertEqual(action,dict(type="end_play"))
        self.assertEqual(p.last_trace["rejected_types"],["use_kill"])
        self.assertEqual(len(p.last_trace["evaluated"]),1)

    def test_combined_can_retarget_instead_of_skip(self):
        action,p=self.choose("combined",{1:-1.,2:3.})
        self.assertEqual(action,dict(type="use_kill",target=2))

    def test_gate_zero_is_rejected_and_positive_retains_fixed_target(self):
        self.assertEqual(self.choose("gate_only",{1:0.,2:3.})[0]["type"],"end_play")
        self.assertEqual(self.choose("gate_only",{1:.01,2:3.})[0]["target"],1)

    def test_fixed_mode_never_invokes_inference(self):
        policy=ProbabilityFixedAblation("fixed")
        obs=toy_observation()
        with patch("sgs2v2.agents.probability.fixed_ablation.sample_physical_beliefs",side_effect=AssertionError):
            self.assertEqual(policy.choose_action(obs),FixedRuleAgent().choose_action(obs))

    def test_invalid_settings(self):
        for kwargs in (dict(mode="bad"),dict(samples=0),dict(samples=True)):
            with self.assertRaises(ValueError):ProbabilityFixedAblation(**kwargs)

    def test_combined_exactly_matches_legacy_over_real_games(self):
        for seed in (201,202,203):
            env=Game(seed,ruleset="v0.3")
            old={s:BeliefGuidedFixedRuleAgent(4, seed+s) for s in range(4)}
            new={s:ProbabilityFixedAblation("combined",4,seed+s) for s in range(4)}
            for _ in range(1000):
                if env.terminal:break
                obs=env.observe(env.current);s=env.current
                a=old[s].choose_action(obs);b=new[s].choose_action(obs)
                self.assertEqual(a,b)
                self.assertEqual(old[s].decisions,new[s].decisions)
                env.step(a)
            self.assertTrue(env.terminal)

    def test_nontactical_has_no_inference_in_any_mode(self):
        obs=setup_game({0:["draw2"]}).observe(0)
        for mode in ("target_only","gate_only","combined"):
            agent=ProbabilityFixedAblation(mode,4,1)
            with patch("sgs2v2.agents.probability.fixed_ablation.sample_physical_beliefs",side_effect=AssertionError):
                self.assertEqual(agent.choose_action(obs),FixedRuleAgent().choose_action(obs))


class DiagnosisTests(unittest.TestCase):
    def test_rollout_reproducible_and_does_not_mutate_source(self):
        env=setup_game({0:["kill"],1:["dodge"]})
        before=deepcopy(env.__dict__)
        rng_states={k:v.getstate() for k,v in before.items() if hasattr(v,"getstate")}
        action=FixedRuleAgent().choose_action(env.observe(0))
        a=continue_fixed(env,action,981);b=continue_fixed(env,action,981)
        self.assertEqual(a,b)
        for key,value in before.items():
            if key in rng_states:
                self.assertEqual(env.__dict__[key].getstate(),rng_states[key])
            else:
                self.assertEqual(env.__dict__[key],value)

    def test_reference_selection_is_deterministic_bounded_and_tactical(self):
        states=selected_states(101,3)
        self.assertLessEqual(len(states),3)
        self.assertEqual([s for s,_ in states],[s for s,_ in selected_states(101,3)])
        self.assertEqual(len({s for s,_ in states}),len(states))
        for _,env in states:
            action=FixedRuleAgent().choose_action(env.observe(env.current))
            self.assertTrue(action["type"].startswith("use_"))

    def test_small_match_diagnostic_and_summary(self):
        config=dict(samples=2,nodes_per_game=2,rollouts=2)
        record=match_pair(("fixed",102,config))
        self.assertEqual(record["rows"][0]["score"]+record["rows"][1]["score"],1.)
        diagnostic=diagnose_game((103,config))
        self.assertTrue(diagnostic["privileged_label_only"])
        for row in diagnostic["calibration"]:
            self.assertGreaterEqual(row["p"],0.);self.assertLessEqual(row["p"],1.)
            self.assertIn(row["y"],(0,1))
        summary=summarize([record],[diagnostic],config,True)
        self.assertEqual(summary["matches"][0]["win_rate"],.5)
        self.assertEqual(summary["diagnostic_games"],1)
        self.assertEqual(ci([.5]*4),[.5,.5])

    def test_summarize_uses_common_seed_blocks_for_mode_differences(self):
        records=[]
        for seed,score in ((1,1.),(2,0.)):
            for mode in ("fixed","combined"):
                value=score if mode=="fixed" else 1-score
                rows=[dict(score=value,counts={},changed_by_type={},candidate_seconds=0) for _ in (0,1)]
                records.append(dict(mode=mode,seed=seed,rows=rows))
        report=summarize(records,[],{},True)
        diff=next(d for d in report["paired_differences"] if d["candidate"]=="combined")
        self.assertEqual(diff["pairs"],2)
        self.assertEqual(diff["win_rate_difference"],0.)


if __name__=="__main__":unittest.main()
