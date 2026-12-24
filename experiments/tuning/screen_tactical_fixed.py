"""Small-budget one-factor screening, validation, and untouched paired test.

Only the opt-in probability/fixed scorer changes. No search, privileged labels,
engine edits, or baseline edits. Checkpoint unit is a whole swapped-team pair.
"""
from __future__ import annotations
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import random
import shutil
import time

from experiments.evaluation.expanded_baselines import atomic_json, source_files
from experiments.evaluation.probability_fixed_diagnosis import ci, observation, check_game, outcome
from experiments.tuning.tune_delayed_fixed import audit_pair, summarize as old_summarize
from sgs2v2.engine import Game
from sgs2v2.agents.baselines.fixed import FixedRuleAgent
from sgs2v2.agents.probability.tuned_fixed import DelayedScoreParams
from sgs2v2.agents.probability.tactical_tuned_fixed import TacticalScoreParams, TacticalTunedFixedAgent

DEFAULT = asdict(TacticalScoreParams())
GRID = {
    "kill_damage": (1.5, 2.5),
    "low_hp_bonus": (1.4, 4.2),
    "kill_finish_bonus": (1.5, 4.5),
    "forced_dodge_value": (.5, 1.4),
    "aoe_cost": (.8, 1.6),
    "duel_cost": (.6, 1.4),
    "delayed_low_hp": (0., .24),
    "response_propensity": (1.,),
    "duel_self_risk": (.75, 1.5),
}


def spec(delayed=None, tactical=None):
    return dict(delayed=dict(asdict(DelayedScoreParams()) if delayed is None else delayed),
                tactical=dict(DEFAULT if tactical is None else tactical))


def group(name, params, opponent=None, **extra):
    return dict(id=name, params=params, opponent=opponent, **extra)


def screen_plan(anchor):
    plan = [group("fixed", None), group("original", spec()), group("anchor", anchor)]
    for field, values in GRID.items():
        for value in values:
            candidate = spec(anchor["delayed"], dict(anchor["tactical"], **{field: value}))
            plan.append(group(f"{field}_{value:g}", candidate, field=field, value=value))
    return plan


def make_agent(params, samples, seed):
    if params is None:
        return FixedRuleAgent()
    return TacticalTunedFixedAgent(DelayedScoreParams(**params["delayed"]),
                                  TacticalScoreParams(**params["tactical"]), samples, seed)


def run_game(g, seed, team, samples):
    env = Game(seed, ruleset="v0.3")
    agents = {p["seat"]: make_agent(g["params"] if p["team"] == team else g["opponent"],
              samples, seed * 1009 + p["seat"] * 7919) for p in env.players}
    counts, uses, rejected, overrides = Counter(), Counter(), Counter(), Counter()
    seconds = 0.
    for step in range(10000):
        if env.terminal:
            break
        obs = observation(env)
        agent = agents[env.current]
        start = time.perf_counter()
        action = agent.choose_action(obs)
        elapsed = time.perf_counter() - start
        if action not in obs["legal_actions"]:
            raise AssertionError("Illegal action")
        if env.players[env.current]["team"] == team:
            seconds += elapsed
            counts["decisions"] += 1
            uses[action["type"]] += 1
            trace = getattr(agent, "last_trace", None)
            if trace:
                counts["overrides"] += trace["changed"]
                rejected.update(trace["rejected_types"])
                if trace["changed"]:
                    overrides[trace["fixed"]["type"]] += 1
        env.step(action)
    if not env.terminal:
        raise RuntimeError("Decision cap exceeded")
    check_game(env)
    return dict(seed=seed, candidate_team=team, score=outcome(env, team),
                turns=env.turn_count, seconds=seconds, counts=dict(counts),
                uses=dict(uses), rejected=dict(rejected), overrides=dict(overrides))


def run_pair(job):
    g, seed, samples = job
    return dict(group=g["id"], seed=seed,
                rows=[run_game(g, seed, team, samples) for team in (0, 1)])


def win_rate(records, name):
    rows = [x for r in records if r["group"] == name for x in r["rows"]]
    if not rows:
        raise ValueError("Missing group")
    return sum(x["score"] == 1. for x in rows) / len(rows)


def rank(records, plan, anchor):
    def key(g):
        distance = sum(abs(float(g["params"][part][k]) - float(anchor[part][k]))
                       for part in anchor for k in anchor[part])
        return (-win_rate(records, g["id"]), distance, g["id"])
    return sorted((g for g in plan if g["params"] is not None), key=key)


def validation_plan(records, plan, anchor):
    candidates = [g for g in plan if g["id"] not in ("fixed", "original")]
    selected = rank(records, candidates, anchor)[:3]
    joint = spec(anchor["delayed"], anchor["tactical"])
    base = win_rate(records, "anchor")
    for field in GRID:
        options = [g for g in plan if g.get("field") == field]
        best = rank(records, options, anchor)[0]
        if win_rate(records, best["id"]) > base:
            joint["tactical"][field] = best["value"]
    response = spec(anchor["delayed"], dict(anchor["tactical"], response_propensity=1.))
    proposed = [group("anchor", anchor), group("original", spec()),
                group("response_calibrated", response)]
    proposed += [group("finalist_" + g["id"], g["params"]) for g in selected]
    proposed += [group("joint", joint)]
    unique, seen = [], set()
    for g in proposed:
        signature = json.dumps(g["params"], sort_keys=True)
        if signature not in seen:
            unique.append(g)
            seen.add(signature)
    return unique


def final_plan(anchor, selected):
    return [group("fixed", None), group("original", spec()), group("anchor", anchor),
            group("selected", selected), group("selected_vs_original", selected, spec()),
            group("selected_vs_anchor", selected, anchor)]


def summarize(records, plan, complete):
    report = old_summarize(records, plan, complete)
    reference = {r["seed"]: sum(x["score"] == 1. for x in r["rows"]) / 2
                 for r in records if r["group"] == "anchor"}
    for g in plan:
        if g["id"] == "anchor" or g["opponent"] is not None:
            continue
        other = {r["seed"]: sum(x["score"] == 1. for x in r["rows"]) / 2
                 for r in records if r["group"] == g["id"]}
        values = [other[s] - reference[s] for s in sorted(other.keys() & reference.keys())]
        if values:
            report["paired_differences"].append(dict(reference="anchor", candidate=g["id"],
                pairs=len(values), win_rate_difference=sum(values) / len(values),
                paired_bootstrap95=ci(values)))
    return report


def render(folder, report, anchor=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    if anchor is not None:
        fig, axes = plt.subplots(3, 3, figsize=(10, 8), sharey=True)
        lookup = {g["id"]: g for g in report["groups"]}
        for ax, field in zip(axes.flat, GRID):
            rows = [(anchor["tactical"][field], lookup["anchor"])]
            rows += [(g["value"], g) for g in report["groups"] if g.get("field") == field]
            rows.sort(key=lambda item: item[0])
            ax.errorbar([x for x, _ in rows], [g["win_rate"] for _, g in rows],
                yerr=[[max(0., g["win_rate"]-g["paired_bootstrap95"][0]) for _, g in rows],
                      [max(0., g["paired_bootstrap95"][1]-g["win_rate"]) for _, g in rows]],
                fmt="o-", capsize=3, lw=1)
            ax.axhline(.5, color="gray", ls="--", lw=.8)
            ax.set(title=field, ylim=(.25, .75), xlabel="Value")
            ax.grid(alpha=.2)
        for ax in axes[:, 0]:
            ax.set_ylabel("Win rate vs fixed")
        fig.tight_layout()
    else:
        fig, ax = plt.subplots(figsize=(8, 4))
        for i, g in enumerate(report["groups"]):
            y = g["win_rate"]
            lo, hi = g["paired_bootstrap95"]
            ax.errorbar(i, y, yerr=[[max(0., y-lo)], [max(0., hi-y)]], fmt="o", capsize=4)
        ax.set_xticks(range(len(report["groups"])),
                      [g["id"].replace("_", "\n") for g in report["groups"]], fontsize=9)
        ax.set(ylabel="Candidate win rate", ylim=(.25, .75))
        ax.axhline(.5, color="gray", ls="--", lw=1)
        ax.grid(axis="y", alpha=.2)
        fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(folder / f"win_rates.{ext}", dpi=200)
    plt.close(fig)


def sources():
    root, files = source_files()
    for name in ("experiments/tuning/screen_tactical_fixed.py",
                 "experiments/tuning/tune_delayed_fixed.py",
                 "experiments/evaluation/probability_fixed_diagnosis.py"):
        files[name] = root / name
    return root, files


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--anchor-selection", type=Path, required=True)
    parser.add_argument("--samples", type=int, default=32)
    parser.add_argument("--screen-pairs", type=int, default=50)
    parser.add_argument("--validation-pairs", type=int, default=80)
    parser.add_argument("--test-pairs", type=int, default=150)
    parser.add_argument("--seed-offset", type=int, default=0)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--resume", action="store_true")
    a = parser.parse_args()
    if min(a.samples, a.screen_pairs, a.validation_pairs, a.test_pairs, a.workers) < 1:
        parser.error("Positive budgets required")
    if max(a.screen_pairs, a.validation_pairs, a.test_pairs) >= 100000 or a.seed_offset < 0:
        parser.error("Seed blocks must remain disjoint")
    frozen = json.loads(a.anchor_selection.read_text(encoding="utf-8"))
    anchor = spec(asdict(DelayedScoreParams(**frozen["extended"])))
    config = {k: v for k, v in vars(a).items() if k not in ("out", "resume", "workers", "anchor_selection")}
    config.update(anchor=anchor, grid=GRID, ruleset="v0.3", seed_starts=[99400000+a.seed_offset,
                  99500000+a.seed_offset, 99600000+a.seed_offset], primary="win rate, ties nearest anchor then id")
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
        render(folder, report, anchor if name == "screen" else None)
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
        plan = final_plan(anchor, selected)
        records = stage_run("blind_test", plan, starts[2], a.test_pairs)
        if {n: hashlib.sha256(f.read_bytes()).hexdigest() for n, f in sources()[1].items()} != hashes:
            raise AssertionError("Sources changed during experiment")
        report = summarize(records, plan, True)
        report["selection"] = selection
        atomic_json(out / "summary.json", report)
        atomic_json(out / "selected_agent.json", dict(
            agent_class="sgs2v2.agents.probability.tactical_tuned_fixed.TacticalTunedFixedAgent",
            delayed_params=selected["delayed"], tactical_params=selected["tactical"],
            samples=a.samples, selection_source="validation only, no test reselection"))
        atomic_json(out / "audit.json", dict(passed=True, sources_unchanged=True, stages=completed,
            no_privileged_labels_used=True, private_observation_boundary=True, card_conservation=True,
            disjoint_splits=True, selection_frozen_before_test=True))
        lines = ["# Tactical scoring: untouched test", "", "| Candidate | Opponent | Games | Wins | Draws | Win rate | Paired 95% CI |",
                 "|---|---|---:|---:|---:|---:|---:|"]
        for g in report["groups"]:
            opponent = "original" if g["id"] == "selected_vs_original" else "anchor" if g["id"] == "selected_vs_anchor" else "fixed"
            lo, hi = g["paired_bootstrap95"]
            lines.append(f"| {g['id']} | {opponent} | {g['games']} | {g['wins']} | {g['draws']} | {g['win_rate']:.2%} | {lo:.2%} to {hi:.2%} |")
        lines += ["", "Selected on independent validation; no test reselection.",
                  "Exploratory seed-block bootstrap intervals, no multiple-comparison correction.",
                  "Fixed self-play is a consistency check, not independent evidence of strength.",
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
