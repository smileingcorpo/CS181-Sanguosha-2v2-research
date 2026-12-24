"""Continue the paired factorial experiment to a fixed seed count and plot aligned results."""
from __future__ import annotations
import argparse
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import random
import time
from experiments.search.benchmark_search_depth import play_job, job_key, paired_contrast, profile_summary, atomic_json


def load_games(paths):
    data = {}
    for directory in paths:
        for path in (directory / 'games').glob('*.json'):
            row = json.loads(path.read_text(encoding='utf-8'))
            if row['key'] in data:
                raise ValueError(f'duplicate game: {row["key"]}')
            data[row['key']] = row
    return data


def aligned(data, profiles, seed_start, seed_count):
    seeds = [s for s in range(seed_start, seed_start + seed_count)
             if all(job_key(p, s, t) in data for p in profiles for t in (0, 1))]
    rows = [data[job_key(p, s, t)] for s in seeds for t in (0, 1) for p in profiles]
    return seeds, rows


def plot_results(rows, seeds, out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    from matplotlib.ticker import PercentFormatter
    fonts = {f.name for f in font_manager.fontManager.ttflist}
    for font in ('Microsoft YaHei', 'SimHei', 'Noto Sans CJK SC'):
        if font in fonts:
            plt.rcParams['font.sans-serif'] = [font]
            break
    plt.rcParams['axes.unicode_minus'] = False
    fig, ax = plt.subplots(figsize=(8.4, 5.1), layout='constrained')
    colors = {'hp_only': '#2878b5', 'material': '#e47830', 'tactical': '#38956a'}
    labels = {'hp_only': '仅体力', 'material': '体力与资源', 'tactical': '加入战术因素'}
    lookup = {(r['profile'], r['seed'], r['candidate_team']): r for r in rows}
    for evaluator in labels:
        means, lowers, uppers = [], [], []
        for depth in range(1, 6):
            blocks = [sum(lookup[(f'd{depth}_{evaluator}', seed, t)]['result'] == 'win'
                          for t in (0, 1)) / 2 for seed in seeds]
            means.append(sum(blocks) / len(blocks))
            rng = random.Random(1100 + depth)
            boots = sorted(sum(rng.choices(blocks, k=len(blocks))) / len(blocks) for _ in range(3000))
            lowers.append(boots[75]); uppers.append(boots[2924])
        ax.plot(range(1, 6), means, marker='o', lw=2.3, color=colors[evaluator], label=labels[evaluator])
        ax.fill_between(range(1, 6), lowers, uppers, color=colors[evaluator], alpha=.11, linewidth=0)
    ax.set(xlabel='搜索深度（决策步）', ylabel='胜率', xticks=range(1, 6), ylim=(0, 1))
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.set_title(f'搜索深度与评分策略  ·  每组 {2 * len(seeds)} 局')
    ax.grid(axis='y', alpha=.2)
    ax.spines[['top', 'right']].set_visible(False)
    ax.legend(frameon=False, ncol=3, loc='upper left')
    fig.savefig(out, dpi=180)
    plt.close(fig)


def update(data, profiles, seed_start, seed_count, output, status, active):
    seeds, rows = aligned(data, profiles, seed_start, seed_count)
    summaries = {p['id']: profile_summary([r for r in rows if r['profile'] == p['id']], seed_start)
                 for p in profiles} if seeds else {}
    contrasts = {str(d): [paired_contrast(rows, f'd{d}_{e}', f'd{d}_material', seed_start)
                           for e in ('hp_only', 'tactical')] for d in range(1, 6)}
    payload = {'status': status, 'updated_utc': datetime.now(timezone.utc).isoformat(),
               'target_seed_pairs': seed_count, 'complete_seed_pairs': len(seeds),
               'aligned_games_per_profile': 2 * len(seeds), 'aligned_seeds': seeds,
               'total_saved_games': len(data), 'active_jobs': active,
               'summaries': summaries, 'evaluator_contrasts': contrasts}
    atomic_json(output / 'combined_summary.json', payload)
    (output / 'STATUS.md').write_text(
        f"# Factorial continuation\n\nStatus: {status}\nUpdated UTC: {payload['updated_utc']}\n"
        f"Completed matched seed pairs: {len(seeds)}/{seed_count}\n"
        f"Aligned games per profile: {2*len(seeds)}/{2*seed_count}\n"
        f"Total saved games: {len(data)}\nActive jobs: {len(active)}\n", encoding='utf-8')
    if seeds:
        plot_results(rows, seeds, output / 'win_rate_by_depth.png')
    return len(seeds)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--original', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--target-seeds', type=int, default=100)
    parser.add_argument('--workers', type=int, default=3)
    parser.add_argument('--plot-only', action='store_true')
    args = parser.parse_args()
    original, output = args.original.resolve(), args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    (output / 'games').mkdir(exist_ok=True)
    (output / 'progress').mkdir(exist_ok=True)
    report = json.loads((original / 'report.json').read_text(encoding='utf-8'))
    root = Path(__file__).resolve().parents[2]
    for path, expected in report['source_sha256'].items():
        source = root / path
        if not source.is_file():
            raise ValueError(f'Saved source path unavailable: {path}. Resume from the '
                             "experiment's frozen source snapshot or original Git revision.")
        if hashlib.sha256(source.read_bytes()).hexdigest() != expected:
            raise ValueError(f'source mismatch: {path}')
    config = report['config']
    profiles = config['profiles']
    start = config['seed']
    data = load_games((original, output))
    if args.plot_only:
        print('matched seed pairs:', update(data, profiles, start, args.target_seeds, output, 'plot_only', []))
        return
    lock = output / 'runner.lock'
    try:
        with lock.open('x', encoding='utf-8') as f:
            import os
            f.write(str(os.getpid()))
    except FileExistsError:
        raise RuntimeError('runner.lock exists; verify process before removing stale lock')
    try:
        jobs = ((p, s, t) for s in range(start, start + args.target_seeds)
                for t in (0, 1) for p in profiles if job_key(p, s, t) not in data)
        pending = {}
        last_update = 0.
        update(data, profiles, start, args.target_seeds, output, 'running', [])
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            exhausted = False
            while pending or not exhausted:
                while len(pending) < args.workers and not exhausted:
                    try:
                        profile, seed, team = next(jobs)
                    except StopIteration:
                        exhausted = True
                        break
                    future = pool.submit(play_job, profile, seed, team, config['samples'], str(output))
                    pending[future] = job_key(profile, seed, team)
                if pending:
                    done, _ = wait(pending, timeout=5, return_when=FIRST_COMPLETED)
                    for future in done:
                        key = pending.pop(future)
                        row = future.result()
                        if row['key'] != key or key in data:
                            raise ValueError(f'duplicate or unexpected job {key}')
                        data[key] = row
                        print(datetime.now(timezone.utc).isoformat(), 'completed', len(data), key, row['result'], flush=True)
                    if time.monotonic() - last_update >= 60:
                        update(data, profiles, start, args.target_seeds, output, 'running', list(pending.values()))
                        last_update = time.monotonic()
        pairs = update(data, profiles, start, args.target_seeds, output, 'complete', [])
        if pairs != args.target_seeds:
            raise RuntimeError(f'expected {args.target_seeds} matched pairs; got {pairs}')
        print('complete:', pairs, 'matched pairs per profile', flush=True)
    except BaseException:
        update(data, profiles, start, args.target_seeds, output, 'failed_or_interrupted', list(pending.values()))
        raise
    finally:
        lock.unlink(missing_ok=True)


if __name__ == '__main__':
    main()
