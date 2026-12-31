"""Pool completed VDMA batches without counting any deck seed twice."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path

from experiments.evaluation.benchmark_belief_rollout import summarize, validate_swapped_rows
from experiments.evaluation.matched_runner import atomic_json

SCORES = {'win': 1., 'draw': .5, 'loss': 0.}


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def load_batches(paths):
    batches = [(Path(path).resolve(), read(Path(path) / 'manifest.json')) for path in paths]
    if not batches:
        raise ValueError('No batches supplied')
    batches.sort(key=lambda item: item[1]['seed_start'])
    common = {k: v for k, v in batches[0][1].items() if k not in ('seed_start', 'pairs_per_matchup')}
    opponents, training_seeds = common['opponents'], common['training_seeds']
    if not opponents or len(set(opponents)) != len(opponents) or not training_seeds:
        raise ValueError('Invalid matchup manifest')
    seen = set()
    for root, manifest in batches:
        if {k: v for k, v in manifest.items() if k not in ('seed_start', 'pairs_per_matchup')} != common:
            raise ValueError(f'Batch configurations differ: {root}')
        start, pairs = manifest['seed_start'], manifest['pairs_per_matchup']
        if start < 0 or pairs < 1 or pairs % len(training_seeds):
            raise ValueError(f'Invalid seed range: {root}')
        seeds = set(range(start, start + pairs))
        if seen & seeds:
            raise ValueError(f'Overlapping deck seed ranges: {root}')
        seen.update(seeds)
        status = read(root / 'status.json')
        if (status.get('status') != 'complete' or status.get('completed_pairs') != pairs * len(opponents)
                or status.get('matchup_counts') != dict.fromkeys(opponents, pairs)):
            raise ValueError(f'Batch is not complete: {root}')
    return batches, common


def rows_for_matchup(root, opponent, start, pairs, training_seeds):
    rows, by_training_seed = [], {s: Counter() for s in training_seeds}
    for offset in range(pairs):
        seed = start + offset
        train_seed = training_seeds[offset % len(training_seeds)]
        record = read(root / 'pairs' / opponent / f'{seed}.json')
        expected = dict(policy_a='vdma', policy_b=opponent, seed=seed,
                        mappo_training_seed=train_seed, vdma_training_seed=train_seed)
        if any(record.get(k) != v for k, v in expected.items()):
            raise ValueError(f'Mismatched pair: {root}, {opponent}, {seed}')
        pair = record['rows']
        validate_swapped_rows(pair, seed)
        for row in pair:
            result = row.get('result')
            if result not in SCORES or row.get('score') != SCORES[result]:
                raise ValueError(f'Invalid game result: {root}, {opponent}, {seed}')
            by_training_seed[train_seed][result] += 1
        rows.extend(pair)
    return rows, by_training_seed


def merge(paths):
    batches, common = load_batches(paths)
    first_seed = batches[0][1]['seed_start']
    reports = []
    for opponent in common['opponents']:
        rows, separate = [], []
        per_seed = {s: Counter() for s in common['training_seeds']}
        for root, manifest in batches:
            start, pairs = manifest['seed_start'], manifest['pairs_per_matchup']
            part, by_seed = rows_for_matchup(root, opponent, start, pairs, common['training_seeds'])
            single = summarize(part, start)
            single.update(seed_start=start, seed_end=start + pairs - 1, by_vdma_training_seed=by_seed)
            separate.append(single)
            rows.extend(part)
            for s, counts in by_seed.items():
                per_seed[s].update(counts)
        pooled = summarize(rows, first_seed)
        pooled.update(policy_a='vdma', policy_b=opponent, batches=separate, by_vdma_training_seed=per_seed)
        reports.append(pooled)
    return dict(complete=True, protocol=common, batches=[dict(name=root.name,
        seed_start=m['seed_start'], pairs_per_matchup=m['pairs_per_matchup']) for root, m in batches],
        results=reports)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('batches', nargs='+', type=Path)
    args = parser.parse_args()
    atomic_json(args.out, merge(args.batches))


if __name__ == '__main__':
    main()
