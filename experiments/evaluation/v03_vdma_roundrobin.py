"""Evaluate validation-selected v0.3 VDMA actors on swapped-seat seed pairs."""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
from itertools import combinations
import json
import os
from pathlib import Path
import time

from experiments.evaluation import v03_learning_roundrobin as local
from experiments.evaluation.benchmark_belief_rollout import summarize
from sgs2v2.agents.paper_vdma.agent import PaperVDMAAgent
from sgs2v2.agents.mcts.enhanced import EnhancedInformationSetMCTSAgent
from sgs2v2.agents.search.agent import MAPMinimaxAgent, MAPRuleAgent

OPPONENTS = ('fixed', 'probability_balanced', 'probability_structure_111',
             'mappo_control', 'mappo_target_context', 'map_rule', 'map_minimax_d2',
             'mcts_prior_b1024', 'mcts_enhanced_b1024')
FOUR_METHODS = ('map_minimax_d2', 'mappo_target_context', 'vdma', 'mcts_enhanced_b4096')
TRAINING_SEEDS = local.TRAINING_SEEDS
VDMA_ACTORS = {}
CORE_FILES = ('sgs2v2/engine.py', 'sgs2v2/expanded.py', 'sgs2v2/physical.py',
              'sgs2v2/agents/mappo/features_v3.py', 'sgs2v2/agents/paper_vdma/agent.py',
              'sgs2v2/agents/paper_vdma/networks.py')


def import_manifest(root, seed_start, pairs):
    paths, provenance = {}, {}
    project = Path(__file__).resolve().parents[2]
    for seed in TRAINING_SEEDS:
        folder = root.resolve() / f'seed_{seed}'
        raw = {name: (folder / name).read_bytes()
               for name in ('config.json', 'best_validation.json', 'status.json')}
        cfg, best, status = (json.loads(raw[name]) for name in raw)
        recorded_sources, cfg = cfg['source_sha256'], cfg['config']
        if (cfg['ruleset'], cfg['mode'], cfg['seed'], cfg['save_best_validation']) != ('v0.3', 'vdma_core', seed, True):
            raise ValueError(f'Unexpected VDMA training config: {folder}')
        if (status['status'] != 'complete' or status['seed'] != seed or status['steps'] < cfg['steps']
                or best['split'] != 'validation' or not 0 <= best['steps'] <= status['steps']):
            raise ValueError(f'Invalid VDMA training or validation record: {folder}')
        valid_start = cfg['validation_seed']
        if seed_start < valid_start + cfg['eval_pairs'] and valid_start < seed_start + pairs:
            raise ValueError(f'VDMA evaluation seeds overlap validation: {folder}')
        for rel in CORE_FILES:
            lf = (project / rel).read_bytes().replace(b'\r\n', b'\n')
            digests = {hashlib.sha256(data).hexdigest() for data in (lf, lf.replace(b'\n', b'\r\n'))}
            if recorded_sources.get(rel) not in digests:
                raise ValueError(f'VDMA training/deployment source mismatch: {folder}: {rel}')
        paths[seed] = folder / 'actor_best.pt'
        provenance[str(seed)] = dict(selected_steps=best['steps'], trained_steps=status['steps'],
            training_opponent=cfg['opponent'], validation_seed=valid_start,
            actor_sha256=local.sha(paths[seed]),
            metadata_sha256={name: hashlib.sha256(data).hexdigest() for name, data in raw.items()})
    return paths, provenance


def load_actors(vdma, provenance, mappo, hashes):
    local.load_actors(mappo, hashes)
    for seed, path in vdma.items():
        meta = provenance[str(seed)]
        if local.sha(path) != meta['actor_sha256']:
            raise ValueError(f'VDMA checkpoint changed: {path}')
        agent = PaperVDMAAgent(path)
        expected = dict(ruleset='v0.3', feature_version=3, mode='vdma_core',
                        seed=seed, steps=meta['selected_steps'])
        if any(agent.metadata.get(k) != v for k, v in expected.items()):
            raise ValueError(f'VDMA checkpoint identity mismatch: {path}')
        VDMA_ACTORS[seed] = agent.actor


def make_policy(name, seat_seed, train_seed):
    if name == 'vdma':
        # Memory and previous action are private to each seat and game, not shared with the weights.
        return PaperVDMAAgent(actor=VDMA_ACTORS[train_seed])
    if name == 'map_rule':
        return MAPRuleAgent()
    if name == 'map_minimax_d2':
        return MAPMinimaxAgent(depth=2, seed=seat_seed, evaluator='material_judgment')
    return local.policy(name, seat_seed, train_seed)


def make_four_method_policy(name, seat_seed, train_seed):
    if name == 'mcts_enhanced_b4096':
        return EnhancedInformationSetMCTSAgent(budget=4096, horizon=24, seed=seat_seed,
            evaluator='material_judgment', root_prior_strength=1., deductive=True,
            prior_ordered_expansion=True)
    return make_policy(name, seat_seed, train_seed)


def play_pair(a, b, seed, train_seed, four_method=False):
    factory = make_four_method_policy if four_method else make_policy
    return dict(policy_a=a, policy_b=b, seed=seed, mappo_training_seed=train_seed,
                vdma_training_seed=train_seed,
                rows=[local.play(seed, team, a, b, train_seed, make_policy=factory,
                                  mcts_budget=4096 if four_method else 1024)
                      for team in (0, 1)])


def validate_pair(record, a, b, seed, train_seed):
    local.validate_pair(record, a, b, seed, train_seed)
    if record.get('vdma_training_seed') != train_seed:
        raise ValueError('VDMA training seed mismatch')


def read_sources():
    return {**local.source_hashes(), f'experiments/evaluation/{Path(__file__).name}': local.sha(__file__)}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--vdma-dir', type=Path, required=True)
    p.add_argument('--mappo-dir', type=Path, required=True, help='Contains control/ and target_context/')
    modes = p.add_mutually_exclusive_group()
    modes.add_argument('--four-method', action='store_true', help='Complete round robin of four representative methods')
    modes.add_argument('--fixed-baseline', action='store_true', help='Play the four representatives against fixed rules only')
    p.add_argument('--reference-manifest', type=Path, help='Original four-method manifest to verify matching settings and models')
    p.add_argument('--pairs', type=int, help='Swapped-team pairs per matchup (default: 500 for four methods, otherwise 102)')
    p.add_argument('--seed', type=int, help='Starting deck seed (default depends on mode)')
    p.add_argument('--workers', type=int, default=2)
    args = p.parse_args()
    if args.reference_manifest and not args.fixed_baseline:
        p.error('--reference-manifest applies to --fixed-baseline only')
    args.four_method = args.four_method or args.fixed_baseline
    if args.pairs is None:
        args.pairs = 500 if args.four_method else 102
    if args.seed is None:
        args.seed = 114000000 if args.four_method else local.PAIR_SEED_START
    if args.pairs < 3 or (not args.four_method and args.pairs % 3) or args.seed < 0 or args.workers < 1:
        p.error('Use at least three pairs (a multiple of three for VDMA-only), a nonnegative seed and positive workers')
    if args.fixed_baseline:
        matchups = [(a, 'fixed') for a in FOUR_METHODS]
    elif args.four_method:
        # Three cheaper matches finish first, then the three ISMCTS matchups.
        matchups = list(combinations(FOUR_METHODS[:-1], 2)) + [(a, FOUR_METHODS[-1]) for a in FOUR_METHODS[:-1]]
    else:
        matchups = [('vdma', name) for name in OPPONENTS]

    def matchup_id(a, b):
        return f'{a}_vs_{b}' if args.four_method else b
    vdma, provenance = import_manifest(args.vdma_dir, args.seed, args.pairs)
    mappo = {(v, s): args.mappo_dir.resolve() / v / f'seed_{s}' / 'actor_best_validation.pt'
             for v in (('target_context',) if args.four_method else ('control', 'target_context')) for s in TRAINING_SEEDS}
    if args.four_method:
        for actor in mappo.values():
            saved = json.loads((actor.parent / 'config.json').read_text(encoding='utf-8'))['config']
            for key, count_key in (('validation_seed','eval_pairs'), ('test_seed','final_pairs')):
                start, count = saved[key], saved[count_key]
                if args.seed < start + count and start < args.seed + args.pairs:
                    raise ValueError(f'Deck seeds overlap MAPPO {key}: {actor}')
    hashes = {f'{v}/seed_{s}': local.sha(path) for (v, s), path in mappo.items()}
    load_args = vdma, provenance, mappo, hashes
    load_actors(*load_args)
    identity = dict(ruleset='v0.3', pairs_per_matchup=args.pairs, seed_start=args.seed,
        opponents=list(OPPONENTS), training_seeds=list(TRAINING_SEEDS),
        pairing='same deck seed and swapped team; round-robin matched training seeds',
        vdma_selection='actor_best.pt, original validation portfolio only', vdma_provenance=provenance,
        mappo_sha256=hashes, source_sha256=read_sources(),
        mcts=dict(engine_steps=4096 if args.four_method else 1024,horizon=24),
        map_minimax=dict(depth=2,evaluator='material_judgment'))
    if args.four_method:
        identity.pop('opponents')
        identity.update(methods=list(FOUR_METHODS), matchups=[list(x) for x in matchups])
    if args.fixed_baseline:
        identity['methods'].append('fixed')
    if args.reference_manifest:
        reference = json.loads(args.reference_manifest.read_text(encoding='utf-8'))
        if reference['methods'] != list(FOUR_METHODS):
            raise ValueError('Reference must contain the original four representative methods')
        for key in ('ruleset','pairs_per_matchup','seed_start','training_seeds','pairing',
                    'vdma_selection','vdma_provenance','mappo_sha256','mcts','map_minimax'):
            if reference[key] != identity[key]:
                raise ValueError(f'Fixed-baseline settings differ from reference: {key}')
        runner = f'experiments/evaluation/{Path(__file__).name}'
        without_runner = lambda sources: {k:v for k,v in sources.items() if k != runner}
        if without_runner(reference['source_sha256']) != without_runner(identity['source_sha256']):
            raise ValueError('Fixed-baseline gameplay source differs from reference')
        identity['reference_manifest_sha256'] = local.sha(args.reference_manifest)
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    lock = out / 'runner.lock'
    with lock.open('x', encoding='ascii') as f:
        f.write(str(os.getpid()))
    started = time.perf_counter()
    done = Counter()
    target = len(matchups) * args.pairs
    reports = []

    def progress(state, **extra):
        local.atomic_json(out / 'status.json', dict(status=state, completed_pairs=sum(done.values()),
            target_pairs=target, matchup_counts=dict(done), elapsed_seconds=time.perf_counter()-started,
            completed_matchups=[matchup_id(r['policy_a'],r['policy_b']) for r in reports], **extra))

    try:
        manifest = out / 'manifest.json'
        if manifest.exists():
            if json.loads(manifest.read_text(encoding='utf-8')) != identity:
                raise ValueError('Existing manifest differs; use fresh output')
        else:
            if any(f != lock for f in out.iterdir()):
                raise ValueError('Output is not empty without a manifest')
            local.atomic_json(manifest, identity)
        jobs = {}
        for a, b in matchups:
            match = matchup_id(a,b)
            jobs[a,b] = []
            done[match] = 0
            for k in range(args.pairs):
                seed, train_seed = args.seed + k, TRAINING_SEEDS[k % len(TRAINING_SEEDS)]
                path = out / 'pairs' / match / f'{seed}.json'
                if path.exists():
                    validate_pair(json.loads(path.read_text()), a, b, seed, train_seed)
                    done[match] += 1
                jobs[a,b].append((seed, train_seed, path))
        progress('running')
        with ProcessPoolExecutor(max_workers=args.workers, initializer=load_actors, initargs=load_args) as pool:
            for (a, b), pairs in jobs.items():
                match = matchup_id(a,b)
                progress('running', active_matchup=match)
                waiting = {pool.submit(play_pair, a, b, seed, train_seed, args.four_method): (seed, train_seed, path)
                           for seed, train_seed, path in pairs if not path.exists()}
                for future in as_completed(waiting):
                    seed, train_seed, path = waiting[future]
                    record = future.result()
                    validate_pair(record, a, b, seed, train_seed)
                    local.atomic_json(path, record)
                    done[match] += 1
                    if done[match] % 5 == 0:
                        progress('running', active_matchup=match)
                rows, by_seed = [], {s: Counter() for s in TRAINING_SEEDS}
                for seed, train_seed, path in pairs:
                    record = json.loads(path.read_text())
                    validate_pair(record, a, b, seed, train_seed)
                    rows.extend(record['rows'])
                    by_seed[train_seed].update(r['result'] for r in record['rows'])
                report = summarize(rows, args.seed)
                report.update(policy_a=a, policy_b=b,
                    opponent_seconds_per_decision=sum(r['opponent_seconds'] for r in rows)
                        / max(1, sum(r['opponent_decisions'] for r in rows)))
                report['by_matched_seed_block' if args.four_method else 'by_vdma_training_seed'] = by_seed
                local.atomic_json(out / 'completed_matchups' / f'{match}.json', report)
                reports.append(report)
                progress('running', active_matchup=match)
        if read_sources() != identity['source_sha256']:
            raise RuntimeError('Source changed during evaluation')
        local.atomic_json(out / 'summary.json', dict(complete=True, results=reports))
        if args.four_method:
            title = '# Fixed-rule baseline comparisons' if args.fixed_baseline else '# Four-method v0.3 round robin'
            lines = [title, '',
                     '| A | B | Games | A win/draw/loss | A win rate | Paired 95% CI | A score rate |',
                     '|---|---|---:|---:|---:|---:|---:|']
            for r in reports:
                low, high = r['paired_bootstrap_95_ci']['win_rate']
                lines.append(f"| {r['policy_a']} | {r['policy_b']} | {r['games']} | "
                    f"{r['wins']}/{r['draws']}/{r['losses']} | {r['win_rate']:.1%} | "
                    f"[{low:.1%}, {high:.1%}] | {r['score_rate']:.1%} |")
            (out / 'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
        progress('complete')
    except BaseException as exc:
        progress('failed', error=repr(exc))
        raise
    finally:
        lock.unlink(missing_ok=True)


if __name__ == '__main__':
    main()
