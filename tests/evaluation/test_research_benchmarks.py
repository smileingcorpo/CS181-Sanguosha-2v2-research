"""Research-design checks: frozen parameters, paired blocks, and evidence diagnostics."""
from dataclasses import asdict
from copy import deepcopy
import unittest
from sgs2v2.engine import Game
from sgs2v2.agents.probability.agent import AgentParams,HeuristicAgent
from experiments.evaluation.probability_robustness import scoring,probability_diagnostic,MODES
from experiments.evaluation.matched_runner import summarize,job_id


class ResearchBenchmarkTests(unittest.TestCase):
    def test_original_is_unchanged_and_extension_changes_one_named_parameter(self):
        base,extension=asdict(scoring('original')),asdict(scoring('history_sensitive'))
        self.assertEqual(base,asdict(AgentParams()))
        self.assertEqual([k for k in base if base[k]!=extension[k]],['threat_target_bonus'])

    def test_job_id_is_order_invariant_but_separates_team_and_profile(self):
        a={'seed':1,'candidate_team':0,'style':'original'}
        self.assertEqual(job_id(a),job_id(dict(reversed(list(a.items())))))
        self.assertNotEqual(job_id(a),job_id({**a,'candidate_team':1}))

    def test_interval_requires_complete_side_pairs(self):
        row={'seed':1,'candidate_team':0,'result':'win','score':1.,'candidate_seconds':0.,'candidate_decisions':1}
        self.assertIsNone(summarize([row,row],True)['paired_win_95_ci'])
        rows=[{**row,'seed':s,'candidate_team':t} for s in (1,2) for t in (0,1)]
        self.assertEqual(summarize(rows,True)['paired_win_95_ci'],[1.,1.])

    def test_truth_audit_does_not_modify_observation_or_score_parameters(self):
        game=Game(41);obs=game.observe(0);original=deepcopy(obs);state=game.full_state()
        counts,errors=probability_diagnostic(game,obs,scoring('original'))
        self.assertEqual(obs,original);self.assertEqual(game.full_state(),state)
        self.assertEqual(counts['audit_states'],1)
        for mode in MODES:
            self.assertGreater(errors[mode]['n'],0)
            self.assertGreaterEqual(errors[mode]['sum'],0.)
            self.assertLessEqual(errors[mode]['sum'],errors[mode]['n'])


if __name__=='__main__':unittest.main()
