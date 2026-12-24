"""Factorial combinations of promising-but-unconfirmed tactical score changes.

All single, pair, triple and four-way combinations of four prior non-worse
settings are tested. No selection based on this study's untouched test seeds.
"""
from __future__ import annotations
import argparse
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
from dataclasses import asdict
import hashlib
from itertools import product, combinations
import json
import os
from pathlib import Path
import random
import shutil
import time

from experiments.evaluation.expanded_baselines import atomic_json
from experiments.evaluation.probability_fixed_diagnosis import ci
from experiments.tuning.tune_delayed_fixed import audit_pair
from experiments.tuning.screen_tactical_fixed import (
    spec, group, rank, run_pair, summarize, sources as parent_sources)
from sgs2v2.agents.probability.tuned_fixed import DelayedScoreParams
from sgs2v2.agents.probability.tactical_tuned_fixed import TacticalScoreParams

# Bit order in mix_ABCD. These all tied anchor (53/100) in the previous screen.
FACTORS = {"kill_damage": 2.5, "low_hp_bonus": 1.4, "aoe_cost": .8, "duel_cost": .6}


def validate_spec(params):
    DelayedScoreParams(**params["delayed"])
    TacticalScoreParams(**params["tactical"])
    if any(params["tactical"][key] == value for key, value in FACTORS.items()):
        raise ValueError("Factorial anchor must differ from every alternative")


def signature(params):
    return json.dumps(params, sort_keys=True)


def changed_count(params, anchor):
    return sum(params[part][key] != anchor[part][key] for part in anchor for key in anchor[part])


def screen_plan(anchor):
    validate_spec(anchor)
    plan = [group("original", spec()), group("fixed", None)]
    for bits in product((0, 1), repeat=4):
        tactical = dict(anchor["tactical"])
        for (key, value), bit in zip(FACTORS.items(), bits):
            if bit:
                tactical[key] = value
        params = spec(anchor["delayed"], tactical)
        name = "mix_" + "".join(map(str, bits)) if any(bits) else "anchor"
        plan.append(group(name, params, bits=list(bits), changes=sum(bits), purpose="factorial"))
    all_four = dict(anchor["tactical"], **FACTORS)
    focused = {
        "all_response": dict(all_four, response_propensity=1.),
        "all_risk_low": dict(all_four, duel_self_risk=.75),
        "all_risk_high": dict(all_four, duel_self_risk=1.5),
        "all_response_risk": dict(all_four, response_propensity=1., duel_self_risk=1.5),
    }
    for name, tactical in focused.items():
        params = spec(anchor["delayed"], tactical)
        plan.append(group(name, params, changes=changed_count(params, anchor), purpose="focused"))
    return plan


def validation_plan(records, plan, anchor):
    # Unlike the previous study, combined proposals need NOT beat their parts
    # on the screen before being allowed into independent validation.
    combined = [g for g in plan if g.get("changes", 0) >= 2]
    singles = [g for g in plan if g.get("changes") == 1]
    top_combined = rank(records, combined, anchor)[:3]
    top_single = rank(records, singles, anchor)[0]
    return [group("anchor", anchor), group("original", spec()),
            dict(top_single, id="single_"+top_single["id"])] + [
            dict(g, id="combo_"+g["id"]) for g in top_combined]


def final_plan(anchor, ranked):
    top_combined = [g for g in ranked if g.get("changes", 0) >= 2][:2]
    best_single = next(g for g in ranked if g.get("changes") == 1)
    proposed = [group("anchor", anchor), group("original", spec()), best_single] + top_combined + [ranked[0]]
    plan, seen = [], set()
    for g in proposed:
        key = signature(g["params"])
        if key not in seen:
            plan.append(group(g["id"], g["params"]))
            seen.add(key)
    best = top_combined[0]
    plan.append(group("best_combo_vs_anchor", best["params"], anchor))
    return plan


def test_roles(anchor, ranked):
    return dict(selected_id=ranked[0]["id"],
                selected_parameters=ranked[0]["params"],
                best_combined_id=next(g["id"] for g in ranked if g.get("changes", 0) >= 2),
                best_single_id=next(g["id"] for g in ranked if g.get("changes") == 1),
                note="IDs refer to unique validation parameter sets, not extra independent replicates")


def interaction_report(records, plan):
    lookup = {tuple(g["bits"]): g["id"] for g in plan if "bits" in g}
    blocks = {}
    for bits, name in lookup.items():
        blocks[bits] = {r["seed"]: sum(x["score"] == 1. for x in r["rows"]) / 2
                        for r in records if r["group"] == name}
    seeds = sorted(set.intersection(*(set(b) for b in blocks.values())))
    if not seeds:
        raise ValueError("No common factorial seed blocks")
    effects = []
    # Difference-in-differences averaged over the other two factors per seed.
    for i, j in combinations(range(4), 2):
        others = [k for k in range(4) if k not in (i, j)]
        values = []
        for seed in seeds:
            contrasts = []
            for tail in product((0, 1), repeat=2):
                terms = {}
                for a, b in product((0, 1), repeat=2):
                    bits = [0]*4
                    bits[i], bits[j] = a, b
                    for k, value in zip(others, tail):
                        bits[k] = value
                    terms[a, b] = blocks[tuple(bits)][seed]
                contrasts.append(terms[1, 1]-terms[1, 0]-terms[0, 1]+terms[0, 0])
            values.append(sum(contrasts)/len(contrasts))
        effects.append(dict(factors=[list(FACTORS)[i], list(FACTORS)[j]],
            interaction=sum(values)/len(values), paired_bootstrap95=ci(values), pairs=len(seeds)))
    zero = (0, 0, 0, 0)
    all_on = (1, 1, 1, 1)
    residuals = []
    for seed in seeds:
        base = blocks[zero][seed]
        single_sum = sum(blocks[tuple(int(k == i) for k in range(4))][seed]-base for i in range(4))
        residuals.append(blocks[all_on][seed]-base-single_sum)
    return dict(pairwise=effects, all_four_beyond_sum_of_singles=dict(
        difference=sum(residuals)/len(residuals), paired_bootstrap95=ci(residuals), pairs=len(seeds)),
        note="Exploratory screen only; seed-block bootstrap, unadjusted for multiple comparisons. Interaction does not imply the combined policy beats anchor.")


def render(folder, report):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    factorial = [g for g in report["groups"] if "bits" in g]
    if len(factorial) == 16:
        import numpy as np
        image = np.zeros((4, 4))
        for g in factorial:
            a, b, c, d = g["bits"]
            image[a*2+b, c*2+d] = g["win_rate"]
        fig, ax = plt.subplots(figsize=(6, 4.8))
        im = ax.imshow(image, vmin=.35, vmax=.65, cmap="RdBu")
        for i in range(4):
            for j in range(4):
                ax.text(j, i, f"{100*image[i,j]:.0f}%", ha="center", va="center", fontsize=12)
        ax.set_xticks(range(4), ["base/base", "base/low", "low/base", "low/low"])
        ax.set_yticks(range(4), ["base/base", "base/low", "high/base", "high/low"])
        ax.set(xlabel="AOE cost / Duel cost", ylabel="Damage value / Low-HP weight")
        fig.colorbar(im, ax=ax, label="Win rate vs fixed")
        fig.tight_layout()
        for ext in ("png", "pdf"):
            fig.savefig(folder/f"factorial_heatmap.{ext}", dpi=200)
        plt.close(fig)
    groups = report["groups"]
    fig, ax = plt.subplots(figsize=(9, max(3.5, .3*len(groups))))
    for i, g in enumerate(groups):
        y = g["win_rate"]
        lo, hi = g["paired_bootstrap95"]
        ax.errorbar(y, i, xerr=[[max(0., y-lo)], [max(0., hi-y)]], fmt="o", capsize=3)
    ax.set_yticks(range(len(groups)), [g["id"] for g in groups], fontsize=9)
    ax.invert_yaxis()
    ax.axvline(.5, color="gray", ls="--", lw=1)
    ax.set(xlabel="Candidate win rate (95% paired interval)", xlim=(.2, .8))
    ax.grid(axis="x", alpha=.2)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(folder/f"win_rates.{ext}", dpi=200)
    plt.close(fig)


def sources():
    root, files = parent_sources()
    name = Path(__file__).relative_to(root).as_posix()
    files[name] = root/name
    return root, files


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--anchor-selection", type=Path, required=True)
    parser.add_argument("--samples", type=int, default=32)
    parser.add_argument("--screen-pairs", type=int, default=50)
    parser.add_argument("--validation-pairs", type=int, default=100)
    parser.add_argument("--test-pairs", type=int, default=200)
    parser.add_argument("--seed-offset", type=int, default=0)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--resume", action="store_true")
    a = parser.parse_args()
    if min(a.samples, a.screen_pairs, a.validation_pairs, a.test_pairs, a.workers) < 1:
        parser.error("Positive budgets required")
    if max(a.screen_pairs, a.validation_pairs, a.test_pairs) >= 100000 or a.seed_offset < 0:
        parser.error("Seed blocks must remain disjoint")
    frozen = json.loads(a.anchor_selection.read_text(encoding="utf-8"))
    anchor = frozen["selected"]
    validate_spec(anchor)
    config = {k: v for k, v in vars(a).items() if k not in ("out", "resume", "workers", "anchor_selection")}
    config.update(anchor=anchor, factors=FACTORS, ruleset="v0.3", seed_starts=[99700000+a.seed_offset,
                  99800000+a.seed_offset, 99900000+a.seed_offset], primary="win rate, ties nearest anchor then id")
    # Normalize tuples so resumed JSON compares identically.
    config = json.loads(json.dumps(config))
    root, files = sources()
    hashes = {n: hashlib.sha256(f.read_bytes()).hexdigest() for n, f in files.items()}
    identity = dict(config=config, sources_sha256=hashes)
    out = a.out.resolve()
    if not out.is_relative_to(root):
        raise ValueError("Outputs must stay in workspace")
    manifest = out / "manifest.json"
    if manifest.exists():
        if not a.resume or json.loads(manifest.read_text(encoding="utf-8")) != identity:
            raise ValueError("Resume identity/source mismatch")
    else:
        if a.resume or (out.exists() and any(out.iterdir())):
            raise ValueError("Need empty output directory")
        for name, path in files.items():
            dest = out / "source_snapshot" / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, dest)
        atomic_json(manifest, identity)
    import msvcrt
    lock = (out / "runner.lock").open("a+b")
    if lock.seek(0, 2) == 0:
        lock.write(b"0")
        lock.flush()
    lock.seek(0)
    msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
    started = time.perf_counter()
    stage, completed = "initialization", {}

    def status(state, done=0, target=0, error=None):
        atomic_json(out / "status.json", dict(status=state, stage=stage, pid=os.getpid(),
            completed_games_in_stage=done, target_games_in_stage=target,
            completed_stages=completed, elapsed_session_seconds=time.perf_counter()-started, error=error))

    def freeze(name, value):
        path = out / name
        if path.exists() and json.loads(path.read_text(encoding="utf-8")) != value:
            raise ValueError("Frozen selection mismatch")
        atomic_json(path, value)

    def stage_run(name, plan, seed_start, pairs):
        nonlocal stage
        stage = name
        folder = out / name
        freeze(f"{name}/design.json", dict(groups=plan, seed_start=seed_start, pairs=pairs, samples=a.samples))
        records, jobs = [], []
        for i in range(pairs):
            order = list(plan)
            random.Random(seed_start+i).shuffle(order)
            for g in order:
                seed = seed_start+i
                path = folder / "pairs" / g["id"] / f"{seed}.json"
                if path.exists():
                    record = json.loads(path.read_text(encoding="utf-8"))
                    audit_pair(record, g, seed)
                    records.append(record)
                else:
                    jobs.append((g, seed, path))
        target = len(plan) * pairs * 2
        status("running", 2*len(records), target)
        last_report = time.perf_counter()
        with ProcessPoolExecutor(max_workers=a.workers) as pool:
            pending, iterator = {}, iter(jobs)
            def refill():
                while len(pending) < a.workers:
                    job = next(iterator, None)
                    if job is None:
                        break
                    g, seed, path = job
                    pending[pool.submit(run_pair, (g, seed, a.samples))] = job
            refill()
            while pending:
                done, _ = wait(pending, timeout=15, return_when=FIRST_COMPLETED)
                for future in done:
                    g, seed, path = pending.pop(future)
                    record = future.result()
                    audit_pair(record, g, seed)
                    atomic_json(path, record)
                    records.append(record)
                refill()
                status("running", 2*len(records), target)
                if time.perf_counter()-last_report > 60 or not pending:
                    atomic_json(folder / "summary.json", summarize(records, plan, not pending))
                    print(f"stage={stage} games={2*len(records)}/{target}", flush=True)
                    last_report = time.perf_counter()
        expected = {(g["id"], seed_start+i) for g in plan for i in range(pairs)}
        if len(records) != len(expected) or {(r["group"], r["seed"]) for r in records} != expected:
            raise AssertionError("Pair coverage mismatch")
        report = summarize(records, plan, True)
        atomic_json(folder / "summary.json", report)
        render(folder, report)
        if name == "screen":
            atomic_json(folder / "interactions.json", interaction_report(records, plan))
        completed[name] = dict(games=target, groups=len(plan), pairs_per_group=pairs)
        status("running", target, target)
        return records

    try:
        starts = config["seed_starts"]
        screen = screen_plan(anchor)
        records = stage_run("screen", screen, starts[0], a.screen_pairs)
        validation = validation_plan(records, screen, anchor)
        freeze("validation_candidates.json", dict(groups=validation, source="screen only"))
        records = stage_run("validation", validation, starts[1], a.validation_pairs)
        ranked = rank(records, validation, anchor)
        selected = ranked[0]["params"]
        selection = dict(selected=selected, selected_id=ranked[0]["id"],
                         ranking=[g["id"] for g in ranked], source="validation only, test unseen")
        freeze("frozen_selection.json", selection)
        plan = final_plan(anchor, ranked)
        freeze("test_candidates.json", dict(groups=plan, source="validation only, frozen before test"))
        records = stage_run("blind_test", plan, starts[2], a.test_pairs)
        if {n: hashlib.sha256(f.read_bytes()).hexdigest() for n, f in sources()[1].items()} != hashes:
            raise AssertionError("Sources changed during experiment")
        report = summarize(records, plan, True)
        report["selection"] = selection
        report["test_roles"] = test_roles(anchor, ranked)
        atomic_json(out / "summary.json", report)
        atomic_json(out / "selected_agent.json", dict(
            agent_class="sgs2v2.agents.probability.tactical_tuned_fixed.TacticalTunedFixedAgent",
            delayed_params=selected["delayed"], tactical_params=selected["tactical"],
            samples=a.samples, selection_source="validation only, no test reselection"))
        atomic_json(out / "audit.json", dict(passed=True, sources_unchanged=True, stages=completed,
            no_privileged_labels_used=True, private_observation_boundary=True, card_conservation=True,
            disjoint_splits=True, selection_frozen_before_test=True))
        lines = ["# Combined tactical parameters: untouched test", "", "| Candidate | Opponent | Games | Wins | Draws | Win rate | Paired 95% CI |",
                 "|---|---|---:|---:|---:|---:|---:|"]
        for g in report["groups"]:
            opponent = "anchor" if g["opponent"] is not None else "fixed"
            lo, hi = g["paired_bootstrap95"]
            lines.append(f"| {g['id']} | {opponent} | {g['games']} | {g['wins']} | {g['draws']} | {g['win_rate']:.2%} | {lo:.2%} to {hi:.2%} |")
        lines += ["", "Selected on independent validation; no test reselection.",
                  "Exploratory seed-block bootstrap intervals, no multiple-comparison correction.",
                  "Duplicate parameter sets are tested once. Combined finalists are reported even if anchor wins validation.",
                  "Scoring/response models only; fixed priorities, eligibility, inference, game rules unchanged.",
                  "Tuned against one fixed opponent. Not time matched. Generalization not established."]
        (out / "RESULTS.md").write_text("\n".join(lines)+"\n", encoding="utf-8")
        stage = "complete"
        status("complete")
    except BaseException as exc:
        status("failed", error=repr(exc))
        raise
    finally:
        lock.seek(0)
        msvcrt.locking(lock.fileno(), msvcrt.LK_UNLCK, 1)
        lock.close()


if __name__ == "__main__":
    main()
