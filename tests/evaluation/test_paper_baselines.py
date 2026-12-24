from collections import Counter
import json
import hashlib
from pathlib import Path
import tempfile
import unittest
from experiments.evaluation.paper_baselines import make_jobs, paired_differences
from experiments.evaluation.matched_runner import job_id
from experiments.training.paper_vdma.run_study import gate, training_command, verify_upstream, verify


class PaperBaselineTests(unittest.TestCase):
    def test_default_schedule_has_7128_unique_games_seat_swaps_and_all_model_pairs(self):
        jobs=make_jobs(Path('example'))
        self.assertEqual(len(jobs),7128);self.assertEqual(len({job_id(j) for j in jobs}),7128)
        pairs=Counter((j['a'],j['b'],j['a_training_seed'],j['b_training_seed'],j['seed']) for j in jobs)
        self.assertTrue(all(n==2 for n in pairs.values()))
        rival=Counter((j['a_training_seed'],j['b_training_seed']) for j in jobs
                      if j['a']=='vdma_core' and j['b']=='mappo_global')
        self.assertEqual(len(rival),9);self.assertEqual(set(rival.values()),{72})
        head=Counter((j['a_training_seed'],j['b_training_seed']) for j in jobs if j['b']=='recurrent_ac')
        self.assertEqual(len(head),9);self.assertEqual(set(head.values()),{72})

    def test_paired_delta_requires_all_six_seat_and_model_outcomes_per_deal(self):
        rows=[]
        for seed in (1,2):
            for training_seed in (11,22,33):
                for team in (0,1):
                    for mode in ('vdma_core','recurrent_ac'):
                        rows.append({'seed':seed,'training_seed':training_seed,'candidate_team':team,
                            'opponent_training_seed':None,'mode':mode,'opponent':'belief_fixed',
                            'result':'win' if mode=='vdma_core' else 'loss'})
        result=paired_differences(rows)['belief_fixed']
        self.assertEqual(result['complete_deal_clusters'],2)
        self.assertEqual(result['paired_95_ci'],[1.,1.])
        self.assertEqual(paired_differences(rows[:-1])['belief_fixed']['complete_deal_clusters'],1)
        with self.assertRaises(ValueError):paired_differences([*rows,rows[0]])

    def test_frozen_manifest_supports_utf8_paper_filenames_on_windows(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            for folder in ('source_snapshot','models','papers'):(root/folder).mkdir()
            name='paper_\u9a8c\u8bc1.pdf'
            (root/'papers'/name).write_bytes(b'paper')
            manifest={'source_sha256':{},'model_sha256':{},
                'paper_sha256':{name:hashlib.sha256(b'paper').hexdigest()}}
            (root/'freeze_manifest.json').write_text(json.dumps(manifest,ensure_ascii=False),encoding='utf-8')
            self.assertEqual(verify(root),manifest)

    def test_cross_snapshot_upstream_verification_checks_artifacts_without_wrong_location_guard(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            for folder in ('source_snapshot','models'):(root/folder).mkdir()
            (root/'source_snapshot'/'a.py').write_bytes(b'source')
            (root/'models'/'a.pt').write_bytes(b'model')
            manifest={'source_sha256':{'a.py':hashlib.sha256(b'source').hexdigest()},
                      'models_sha256':{'a.pt':hashlib.sha256(b'model').hexdigest()}}
            (root/'freeze_manifest.json').write_text(json.dumps(manifest))
            self.assertEqual(verify_upstream(root),manifest)
            (root/'models'/'a.pt').write_bytes(b'changed')
            with self.assertRaises(ValueError):verify_upstream(root)

    def test_queue_will_not_start_training_on_running_or_failed_upstream(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            self.assertFalse(gate(root)[0])
            for status in ('running','failed','interrupted'):
                (root/'study_status.json').write_text(json.dumps({'status':status}))
                self.assertFalse(gate(root)[0])
            (root/'study_status.json').write_text(json.dumps({'status':'complete'}))
            with self.assertRaises(ValueError):gate(root)
            (root/'study_status.json').write_text(json.dumps({'status':'complete',
                'pilot_completed_games':108,'main_completed_games':9720}))
            self.assertTrue(gate(root)[0])
            cmd=training_command(root,'vdma_core',11)
            self.assertIn('--resume',cmd);self.assertNotIn('--stop-after-updates',cmd)


if __name__=='__main__':unittest.main()
