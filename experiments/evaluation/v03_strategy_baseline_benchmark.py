"""Frozen v0.3 representatives versus the public-information strategy baseline."""
from __future__ import annotations

import argparse
from functools import lru_cache, partial
import json
from pathlib import Path

from experiments.evaluation import v03_learning_roundrobin as common
from experiments.evaluation import v03_vdma_roundrobin as vdma
from experiments.evaluation.matched_runner import run_matched
from sgs2v2.agents.baselines.fixed import FixedRuleAgent
from sgs2v2.agents.mappo.agent import MAPPOAgent
from sgs2v2.agents.mcts.guided import RuleGuidedInformationSetMCTSAgent
from sgs2v2.agents.paper_vdma.agent import PaperVDMAAgent
from sgs2v2.agents.probability.strategy_fixed import StrategyFixedAgent
from sgs2v2.agents.search.agent import MAPMinimaxAgent

ROOT = Path(__file__).resolve().parents[2]
SEED = 120400000
BASELINE = 'strategy_public'
MCTS_BUDGET = 4096
SUITES = {
    'fast': ('old_fixed', 'strategy_map', 'strategy_marginal', 'mappo_c011_validation',
             'mappo_minibatch512_terminal', 'vdma'),
    'minimax': ('map_minimax_d5',),
    'mcts': ('mcts_prior_b4096', 'mcts_enhanced_b4096'),
}
MAPPO = {
    'mappo_c011_validation': ('v03_mappo_fixed_combinations/training/confirm/c011', (91, 92, 93),
                              'actor_best_validation.pt', {'entropy': .02, 'learning_rate': .0003,
                                                           'learning_rate_final': .000075}),
    'mappo_minibatch512_terminal': ('v03_mappo_fixed_wide/training/confirm/larger_minibatch', (81, 82, 83),
                                    'actor_latest.pt', {'minibatch': 512}),
}


def require(meta, expected, path):
    if any(meta.get(k) != v for k, v in expected.items()):
        raise ValueError(f'Unexpected checkpoint metadata: {path}: expected {expected}')


def ensure_disjoint(seed, pairs, config, split, count):
    start = config[split]
    if seed < start + config[count] and start < seed + pairs:
        raise ValueError(f'Benchmark seed range overlaps {split}')


@lru_cache(maxsize=9)
def load_checkpoint(name, filename, digest):
    import torch

    torch.set_num_threads(1)
    path = ROOT / filename
    if common.sha(path) != digest:
        raise ValueError(f'Checkpoint changed: {path}')
    if name == 'vdma':
        return PaperVDMAAgent(path)
    return MAPPOAgent(path)


def checkpoint_manifest(seed, pairs):
    result = {}
    for name, (directory, seeds, filename, hyperparams) in MAPPO.items():
        models = []
        for train_seed in seeds:
            folder = ROOT / 'generated_data' / directory / f'seed_{train_seed}'
            config = json.loads((folder / 'config.json').read_text())['config']
            status = json.loads((folder / 'status.json').read_text())
            require(config, {'seed': train_seed, 'ruleset': 'v0.3', 'opponent': 'fixed',
                             'target_context': True, **hyperparams}, folder)
            require(status, {'status': 'complete', 'seed': train_seed}, folder)
            ensure_disjoint(seed, pairs, config, 'validation_seed', 'eval_pairs')
            ensure_disjoint(seed, pairs, config, 'test_seed', 'final_pairs')
            path = folder / filename
            rel, digest = path.relative_to(ROOT).as_posix(), common.sha(path)
            bot = load_checkpoint(name, rel, digest)
            require(bot.metadata, {'ruleset': 'v0.3', 'feature_version': 4, 'seed': train_seed,
                                  'opponent': 'fixed', 'critic_mode': 'centralized'}, folder)
            steps = bot.metadata['steps']
            if filename == 'actor_latest.pt':
                require(bot.metadata, {'steps': status['steps']}, folder)
            else:
                require(bot.metadata, {'selection_split': 'validation_only'}, folder)
                if not 0 <= steps <= status['steps']:
                    raise ValueError(f'Bad validation checkpoint step: {path}')
            models.append(dict(path=rel, sha256=digest, training_seed=train_seed, steps=steps))
        result[name] = models
    paths, provenance = vdma.import_manifest(
        ROOT / 'generated_data/repaired_v03_parallel_59af422/device_04_vdma', seed, pairs)
    result['vdma'] = []
    for train_seed, path in paths.items():
        info = provenance[str(train_seed)]
        rel = path.relative_to(ROOT).as_posix()
        bot = load_checkpoint('vdma', rel, info['actor_sha256'])
        require(bot.metadata, dict(ruleset='v0.3', feature_version=3, mode='vdma_core',
                                   seed=train_seed, steps=info['selected_steps']), path)
        result['vdma'].append(dict(path=rel, sha256=info['actor_sha256'], training_seed=train_seed,
                                  steps=info['selected_steps'], training_provenance=info))
    return result


def make_policy(name, seat_seed, slot, *, checkpoints):
    if name == 'old_fixed':
        return FixedRuleAgent()
    if name in (BASELINE, 'strategy_map', 'strategy_marginal'):
        return StrategyFixedAgent('all', name.removeprefix('strategy_'))
    if name == 'map_minimax_d5':
        return MAPMinimaxAgent(depth=5, evaluator='material_judgment', seed=seat_seed)
    if name == 'mcts_prior_b4096':
        return RuleGuidedInformationSetMCTSAgent(budget=MCTS_BUDGET, horizon=24, seed=seat_seed,
                                                evaluator='material', root_prior_strength=1.)
    if name == 'mcts_enhanced_b4096':
        return vdma.make_four_method_policy(name, seat_seed, slot)
    model = checkpoints[name][slot]
    bot = load_checkpoint(name, model['path'], model['sha256'])
    # VDMA has per-seat recurrent state; only the network weights are shared.
    return PaperVDMAAgent(actor=bot.actor) if name == 'vdma' else bot


def play(job, *, checkpoints):
    candidate = job['candidate']
    row = common.play(job['seed'], job['candidate_team'], candidate, BASELINE, job['slot'],
                      make_policy=partial(make_policy, checkpoints=checkpoints), mcts_budget=MCTS_BUDGET)
    row['group'] = job['group']
    row['training_seed'] = checkpoints[candidate][job['slot']]['training_seed'] if candidate in checkpoints else None
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--suite', choices=SUITES, required=True)
    parser.add_argument('--pairs', type=int, default=501)
    parser.add_argument('--seed', type=int, default=SEED)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    if args.pairs < 3 or args.pairs % 3 or args.seed < 0 or args.workers < 1:
        parser.error('Use a positive multiple of three pairs, a nonnegative seed, and positive workers')
    candidates = SUITES[args.suite]
    checkpoints = checkpoint_manifest(args.seed, args.pairs) if args.suite == 'fast' else {}
    config = dict(seed=args.seed, pairs=args.pairs, ruleset='v0.3', opponent=BASELINE,
                  swap_teams=True, candidates=list(candidates), checkpoints=checkpoints,
                  checkpoint_assignment='fixed rotation by seed offset; same model on the two sides',
                  mcts_engine_step_budget=MCTS_BUDGET, mcts_horizon=24)
    jobs = [dict(seed=args.seed+i, candidate_team=team, candidate=name, slot=i % 3,
                 group=f'{name}_vs_{BASELINE}')
            for name in candidates for i in range(args.pairs) for team in (0, 1)]
    run_matched(args.out, config, jobs, partial(play, checkpoints=checkpoints),
                workers=args.workers, resume=args.resume)


if __name__ == '__main__':
    main()
