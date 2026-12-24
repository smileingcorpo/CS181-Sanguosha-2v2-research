"""Runtime I/O adapter must never silently alter or discard algorithm errors/data."""
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import unittest
from unittest.mock import patch
from experiments.maintenance.resume_frozen_mappo import retry_writer,preserve_log_tail


class RecoveryIOTests(unittest.TestCase):
    def test_retry_only_permission_failure_and_forward_exact_payload(self):
        payload={'same':'object'};calls=[]
        def writer(path,obj):
            calls.append((path,obj))
            if len(calls)<3:raise PermissionError('Sharing violation')
            return obj
        with patch('experiments.maintenance.resume_frozen_mappo.time.sleep'):
            self.assertIs(retry_writer(writer)('status.json',payload),payload)
        self.assertEqual(len(calls),3)
        self.assertTrue(all(obj is payload for path,obj in calls))

    def test_other_error_propagates_without_retry(self):
        calls=[]
        def writer(*args):calls.append(1);raise ValueError('Not a transient I/O error')
        with self.assertRaises(ValueError):retry_writer(writer)('file',{})
        self.assertEqual(len(calls),1)

    def test_persistent_permission_failure_is_bounded(self):
        def writer(*args):raise PermissionError('Permanent failure')
        with patch('experiments.maintenance.resume_frozen_mappo.time.sleep') as sleep:
            with self.assertRaises(PermissionError):retry_writer(writer,3)('file',{})
        self.assertEqual(sleep.call_count,2)

    def test_training_atomic_json_retries_transient_replace(self):
        from experiments.training.train_mappo import atomic_json
        original_replace=Path.replace
        attempts=[]
        def flaky(path,target):
            attempts.append(1)
            if len(attempts)==1:raise PermissionError('Transient file reader')
            return original_replace(path,target)
        with TemporaryDirectory() as temp:
            path=Path(temp)/'status.json'
            with patch.object(Path,'replace',flaky), patch('experiments.maintenance.resume_frozen_mappo.time.sleep'):
                atomic_json(path,{'status':'ok'})
            self.assertEqual(json.loads(path.read_text()),{'status':'ok'})
            self.assertEqual(len(attempts),2)

    def test_rollback_preserves_original_logs_and_checkpoint_boundary(self):
        with TemporaryDirectory() as temp:
            path=Path(temp)/'metrics.jsonl';backup=Path(temp)/'backup';backup.mkdir()
            original=''.join(json.dumps({'steps':step})+'\n' for step in (10,20,30))
            path.write_text(original,encoding='utf-8')
            preserve_log_tail(path,backup,20)
            self.assertEqual((backup/'metrics.jsonl').read_text(),original)
            self.assertEqual([json.loads(s)['steps'] for s in path.read_text().splitlines()],[10,20])


if __name__=='__main__':unittest.main()
