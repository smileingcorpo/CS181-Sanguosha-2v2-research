"""Uniform blind tournament for independently trained v0.3 MAPPO/VDMA seeds."""
from __future__ import annotations
import argparse
import json
import numpy as np
import torch
from pathlib import Path
from experiments.evaluation.v03_learning_benchmark import (
    load_models, play_pair, sha, source_hashes, validate_completed_pair,
)
from experiments.evaluation.benchmark_belief_rollout import validate_swapped_rows

GROUPS = ({"id": "mappo_vs_fixed", "a": "mappo", "b": "fixed"},
          {"id": "vdma_vs_fixed", "a": "vdma", "b": "fixed"},
          {"id": "mappo_vs_vdma", "a": "mappo", "b": "vdma"})


def atomic_json(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")
    tmp.replace(path)


def summarize_clustered(by_training_seed, bootstrap_seed=918273, reps=20000):
    """Crossed bootstrap: train seeds and common game pairs are resampled independently.

    A selected game-pair index is shared across all selected training seeds,
    preserving the common-random-number evaluation design. Seat swaps stay intact.
    """
    ordered = sorted(by_training_seed)
    if not ordered or reps < 100:
        raise ValueError("Need training seeds and at least 100 bootstrap replications")
    lengths = {len(by_training_seed[s]) for s in ordered}
    if len(lengths) != 1 or not next(iter(lengths)):
        raise ValueError("Training seeds need equal nonempty game-pair sets")
    identities = [[pair['seed'] for pair in by_training_seed[s]] for s in ordered]
    if len(set(identities[0])) != len(identities[0]):
        raise ValueError("Duplicate evaluation game seed")
    if any(ids != identities[0] for ids in identities):
        raise ValueError("Training runs must share ordered evaluation game seeds")
    for s in ordered:
        for pair in by_training_seed[s]:
            validate_swapped_rows(pair['rows'], pair['seed'])
    matrix = np.array([[sum(r['result'] == 'win' for r in pair['rows']) / 2.
                        for pair in by_training_seed[s]] for s in ordered])
    rates = matrix.mean(axis=1)
    rng = np.random.default_rng(bootstrap_seed)
    boot = []
    for _ in range(reps):
        train_ids = rng.integers(0, len(ordered), len(ordered))
        game_ids = rng.integers(0, matrix.shape[1], matrix.shape[1])
        boot.append(float(matrix[np.ix_(train_ids, game_ids)].mean()))
    low, high = np.quantile(boot, [.025, .975])
    n = matrix.size * 2
    return {"training_seeds": ordered, "n_training_seeds": len(ordered),
            "mean_training_seed_win_rate": float(rates.mean()),
            "sd_across_training_seeds": float(rates.std(ddof=1)) if len(ordered)>1 else 0.,
            "crossed_bootstrap_95_ci": [float(low), float(high)],
            "pooled_games": n, "pooled_wins": int(matrix.sum()*2),
            "pooled_win_rate": float(matrix.mean())}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--training-root", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seeds", type=int, nargs="+", required=True)
    p.add_argument("--pairs", type=int, default=100)
    p.add_argument("--test-seed", type=int, default=97000000)
    a = p.parse_args()
    if a.pairs < 2 or a.test_seed < 0 or len(set(a.seeds)) != len(a.seeds):
        p.error("invalid test pairs, seed, or duplicate training seeds")
    torch.set_num_threads(1)
    root, out = a.training_root.resolve(), a.out.resolve()
    checkpoint_hashes = {}
    for training_seed in a.seeds:
        for method, filename in (("mappo", "actor_best_validation.pt"), ("vdma", "actor_best.pt")):
            path = root / f"{method}_seed{training_seed}" / filename
            if not path.is_file():
                raise FileNotFoundError(path)
            checkpoint_hashes[path.relative_to(root).as_posix()] = sha(path)
    config = {"ruleset": "v0.3", "training_seeds": a.seeds, "test_seed_pairs": a.pairs,
              "test_seed_start": a.test_seed, "groups": list(GROUPS),
              "checkpoint_selection": "actor_best validation checkpoint",
              "paired_swapped_seats": True,
              "interval": "crossed bootstrap over training seeds and common paired game seeds",
              "checkpoint_sha256": checkpoint_hashes,
              "source_sha256": source_hashes(),
              "evaluator_sha256": sha(Path(__file__))}
    manifest = out / "manifest.json"
    if manifest.exists():
        if json.loads(manifest.read_text(encoding="utf-8")) != config:
            raise ValueError("benchmark manifest mismatch")
    elif out.exists() and any(out.iterdir()):
        raise ValueError("nonempty output without manifest")
    else:
        atomic_json(manifest, config)
    summaries = {g["id"]: {} for g in GROUPS}
    for idx, train_seed in enumerate(a.seeds, 1):
        mappo_path = root / f"mappo_seed{train_seed}" / "actor_best_validation.pt"
        vdma_path = root / f"vdma_seed{train_seed}" / "actor_best.pt"
        if not mappo_path.is_file() or not vdma_path.is_file():
            raise FileNotFoundError(f"missing selected Actor for training seed {train_seed}")
        models = load_models(mappo_path, vdma_path)
        for gi, group in enumerate(GROUPS):
            rows = []
            for offset in range(a.pairs):
                seed = a.test_seed + offset
                path = out / f"seed_{train_seed}" / group["id"] / f"{seed}.json"
                existing = path.exists()
                if existing:
                    record = json.loads(path.read_text(encoding="utf-8"))
                else:
                    record = play_pair(group, seed, models)
                    record["training_seed"] = train_seed
                validate_completed_pair(record, group, seed)
                if record.get("training_seed") != train_seed:
                    raise ValueError(f"corrupt/mismatched training seed: {path}")
                if not existing:
                    atomic_json(path, record)
                rows.append(record)
            summaries[group["id"]][str(train_seed)] = {
                "games": 2 * len(rows),
                "wins": sum(row["result"] == "win" for pair in rows for row in pair["rows"]),
                "win_rate": sum(row["result"] == "win" for pair in rows for row in pair["rows"])/(2*len(rows)),
                "candidate_team0_wins": sum(r["result"] == "win" for pair in rows for r in pair["rows"] if r["candidate_team"] == 0),
                "candidate_team1_wins": sum(r["result"] == "win" for pair in rows for r in pair["rows"] if r["candidate_team"] == 1)}
            atomic_json(out / f"seed_{train_seed}" / f"summary_{group['id']}.json",
                        summaries[group["id"]][str(train_seed)])
        atomic_json(out / "status.json", {"status": "running", "training_seeds_completed": idx,
                    "training_seeds_total": len(a.seeds), "current_training_seed": train_seed})

    clustered = {}
    for group in GROUPS:
        per_seed = {}
        for train_seed in a.seeds:
            pairs = [json.loads(path.read_text(encoding="utf-8"))
                     for path in sorted((out / f"seed_{train_seed}" / group["id"]).glob("*.json"))]
            per_seed[train_seed] = pairs
        clustered[group["id"]] = summarize_clustered(per_seed)
    atomic_json(out / "summary.json", {"config": config, "groups": clustered,
                "per_training_seed": summaries})
    atomic_json(out / "status.json", {"status": "complete", "training_seeds_completed": len(a.seeds),
                "training_seeds_total": len(a.seeds)})


if __name__ == "__main__":
    main()
