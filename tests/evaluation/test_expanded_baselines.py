import unittest
from copy import deepcopy
from tempfile import TemporaryDirectory
from pathlib import Path
from experiments.evaluation.expanded_baselines import groups,play_pair,audit_pair,prepare,summarize

CONFIG={'ruleset':'v0.2','pairs':1,'seed':73140000,'depth':1,'samples':1,'decision_cap':10000}


class ExpandedBaselinesTests(unittest.TestCase):
    def test_design_has_six_main_and_separate_inference_controls(self):
        plan=groups()
        self.assertEqual(len(plan),8)
        self.assertEqual(sum(x['purpose']=='main' for x in plan),6)
        self.assertEqual(len({x['id'] for x in plan}),8)
        self.assertTrue(any(x['a']=='prior' and x['b']=='probability' for x in plan))

    def test_reproducible_pair_and_audit_rejects_duplicates_and_wrong_result(self):
        group=groups()[0]
        first=play_pair((group,CONFIG['seed'],CONFIG));second=play_pair((group,CONFIG['seed'],CONFIG))
        self.assertEqual([x['trajectory_sha256'] for x in first['rows']],[x['trajectory_sha256'] for x in second['rows']])
        audit_pair(first,group,CONFIG['seed'],CONFIG)
        damaged=deepcopy(first);damaged['rows'][1]['team_a']=damaged['rows'][0]['team_a']
        with self.assertRaises(ValueError):audit_pair(damaged,group,CONFIG['seed'],CONFIG)
        damaged=deepcopy(first);damaged['rows'][0]['result']='bad'
        with self.assertRaises(ValueError):audit_pair(damaged,group,CONFIG['seed'],CONFIG)
        damaged=deepcopy(first);damaged['rows'][0]['policy_a']='probability'
        with self.assertRaises(ValueError):audit_pair(damaged,group,CONFIG['seed'],CONFIG)
        summary=summarize([first],CONFIG)
        self.assertFalse(summary['complete']);self.assertEqual(summary['completed_games'],2)
        self.assertEqual(summary['groups'][0]['seed_pairs'],1)

    def test_v03_pairs_check_physical_identity_and_record_judgments(self):
        config = {**CONFIG, 'ruleset': 'v0.3'}
        group = groups()[0]
        pair = play_pair((group, config['seed'], config))
        audit_pair(pair, group, config['seed'], config)
        for row in pair['rows']:
            self.assertTrue(row['physical_identity_checked'])
            self.assertIn('event_counts', row)
            self.assertIn('judgment_outcomes', row)
            self.assertEqual(row['event_counts'].get('judgment', 0),
                             sum(sum(counts.values()) for counts in row['judgment_outcomes'].values()))
        damaged = deepcopy(pair)
        damaged['rows'][0]['physical_identity_checked'] = False
        with self.assertRaises(ValueError):
            audit_pair(damaged, group, config['seed'], config)

    def test_summary_is_independent_of_parallel_completion_order(self):
        group=groups()[0]
        pair=play_pair((group,CONFIG['seed'],CONFIG))
        records=[]
        for i,outcome in enumerate(('win','loss','draw','win')):
            value=deepcopy(pair);value['seed']+=i
            for row in value['rows']:
                row['seed']=value['seed'];row['result']=outcome
                row['winner']=row['team_a'] if outcome=='win' else 1-row['team_a'] if outcome=='loss' else None
            records.append(value)
        self.assertEqual(summarize(records,CONFIG),summarize(list(reversed(records)),CONFIG))

    def test_resume_requires_identical_manifest_and_copies_runtime(self):
        with TemporaryDirectory() as directory:
            out=Path(directory)/'study';manifest=prepare(out,CONFIG)
            self.assertTrue((out/'source_snapshot/sgs2v2/engine.py').exists())
            self.assertEqual(manifest,prepare(out,CONFIG,True))
            with self.assertRaises(ValueError):prepare(out,CONFIG)
            changed={**CONFIG,'depth':2}
            with self.assertRaises(ValueError):prepare(out,changed,True)


if __name__=='__main__':unittest.main()
