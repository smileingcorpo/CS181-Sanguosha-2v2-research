"""Checks for paired checkpoint comparison and exact frozen-training reconstruction."""
from pathlib import Path
import json
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import numpy as np

from experiments.training.checkpoint_comparison import verify_update, paired_matrix, bootstrap_mean


class CheckpointComparisonTests(unittest.TestCase):
    def test_metric_verification_excludes_only_wall_clock_and_rejects_divergence(self):
        row = {'steps': 8, 'update': 1, 'actor_loss': .125, 'completed_games': 2, 'elapsed_seconds': 30.}
        verify_update(row, {**row, 'elapsed_seconds': 99.})
        with self.assertRaisesRegex(ValueError, 'diverged'):
            verify_update(row, {**row, 'actor_loss': .126})
        with self.assertRaisesRegex(ValueError, 'Missing'):
            verify_update(row, {'steps': 8})

    def test_pair_matrix_checks_both_seats_and_counts_draw_as_zero_wins(self):
        rows = [{'seed': 70, 'candidate_team': 0, 'result': 'win'},
                {'seed': 70, 'candidate_team': 1, 'result': 'draw'}]
        self.assertEqual(paired_matrix(rows, 1, 70).tolist(), [.5])
        with self.assertRaisesRegex(ValueError, 'Incomplete'):
            paired_matrix(rows[:1], 1, 70)
        with self.assertRaisesRegex(ValueError, 'Duplicate'):
            paired_matrix(rows + rows[:1], 1, 70)

    def test_bootstrap_preserves_matched_differences(self):
        identical_difference = np.zeros((3, 10))
        summary = bootstrap_mean(identical_difference, 100)
        self.assertEqual(summary['ci95'], [0., 0.])
        self.assertEqual(summary['mean'], 0.)
        summary = bootstrap_mean(np.ones((3, 10)) * .5, 100)
        self.assertEqual(summary['ci95'], [.5, .5])
        self.assertEqual(summary['training_seeds'], 3)

    def test_frozen_reconstruction_matches_metrics_and_endpoint_weights(self):
        from experiments.training.train_mappo import main
        root = Path(__file__).resolve().parents[2]
        with TemporaryDirectory(prefix='sgs_checkpoint_comparison_') as temporary:
            temporary = Path(temporary)
            reference = temporary / 'reference'
            run = reference / 'local_seed11'
            argv = ['train', '--out', str(run), '--steps', '16', '--seed', '11', '--critic-mode', 'local',
                    '--hidden', '16', '--n-envs', '2', '--horizon', '4', '--epochs', '1', '--minibatch', '8',
                    '--eval-every', '100000', '--eval-pairs', '1', '--final-pairs', '1']
            with patch.object(sys, 'argv', argv):
                main()
            config = json.loads((run / 'config.json').read_text())
            snapshot = reference / 'source_snapshot'
            for name in config['source_sha256']:
                target = snapshot / name
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(root / name, target)
            for name in ('experiments/__init__.py', 'experiments/evaluation/__init__.py'):
                path = snapshot / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.touch()
            out = temporary / 'study'
            command = [sys.executable, '-B', str(root / 'experiments/training/checkpoint_comparison.py'),
                       '--worker', '--reference', str(reference), '--out', str(out), '--run', 'local_seed11',
                       '--pairs', '1', '--milestones', '8', '16']
            result = subprocess.run(command, capture_output=True, text=True, timeout=60)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            status = json.loads((out / 'local_seed11/status.json').read_text())
            self.assertEqual(status['status'], 'complete')
            self.assertEqual(status['verified_updates'], 2)
            for step in (8, 16):
                summary = json.loads((out / f'local_seed11/evaluations/{step}/summary.json').read_text())
                self.assertEqual(summary['games'], 2)
            # A second invocation must resume safely without duplicating any game or metric.
            result = subprocess.run(command, capture_output=True, text=True, timeout=60)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            games = (out / 'local_seed11/evaluations/8/games.jsonl').read_text().splitlines()
            self.assertEqual(len(games), 2)
            metrics = (out / 'local_seed11/replay_metrics.jsonl').read_text().splitlines()
            self.assertEqual(len(metrics), 2)


if __name__ == '__main__':
    unittest.main()
