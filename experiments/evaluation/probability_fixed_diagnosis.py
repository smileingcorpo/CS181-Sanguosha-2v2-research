"""Checkpointed override ablation and privileged offline scoring diagnosis.

Actors receive only observations. Diagnostic rollouts use a cloned TRUE current
state, randomize future deck order, then use fixed policies for EVERY seat.
Those labels are never available to deployed actors or used to tune them here.
"""
from __future__ import annotations
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
import hashlib
import json
import os
from pathlib import Path
import random
import shutil
import time

from experiments.evaluation.expanded_baselines import atomic_json, source_files
from sgs2v2.engine import Game, card_kind_counts
from sgs2v2.agents.baselines.fixed import FixedRuleAgent
from sgs2v2.agents.probability.fixed_ablation import ProbabilityFixedAblation, MODES
from sgs2v2.agents.probability.belief_fixed import TACTICAL


def ci(values, seed=219):
    if not values:
        return None
    import numpy as np
    arr = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    means = arr[rng.integers(len(arr), size=(6000, len(arr)))].mean(axis=1)
    return [float(x) for x in np.quantile(means, [.025, .975])]


def check_game(env):
    if env.card_conservation() != Counter(env.card_counts):
        raise AssertionError("Card conservation failed")


def observation(env):
    obs = env.observe(env.current)
    if any(p["hand"] is not None for p in obs["players"] if p["seat"] != env.current):
        raise AssertionError("Private observation boundary failed")
    return obs


def outcome(env, team):
    return .5 if env.winner is None else float(env.winner == team)


def play_game(mode, seed, team, samples):
    env = Game(seed, ruleset="v0.3")
    policies = {p["seat"]: (ProbabilityFixedAblation(mode, samples, seed * 1009 + p["seat"] * 7919)
                if p["team"] == team else FixedRuleAgent()) for p in env.players}
    counts, changed_by_type = Counter(), Counter()
    seconds = 0.
    for _ in range(10000):
        if env.terminal:
            break
        obs = observation(env)
        policy = policies[env.current]
        tick = time.perf_counter()
        action = policy.choose_action(obs)
        elapsed = time.perf_counter() - tick
        if env.players[env.current]["team"] == team:
            seconds += elapsed
            counts["decisions"] += 1
            trace = policy.last_trace
            counts["tactical_nodes"] += trace["fixed"]["type"] in TACTICAL
            counts["changed"] += trace["changed"]
            counts["rejected_types"] += len(trace["rejected_types"])
            if trace["changed"]:
                changed_by_type[trace["fixed"]["type"]] += 1
        if action not in obs["legal_actions"]:
            raise AssertionError("Illegal action")
        env.step(action)
    if not env.terminal:
        raise RuntimeError("Decision cap exceeded")
    check_game(env)
    return dict(seed=seed, candidate_team=team, score=outcome(env, team),
                turns=env.turn_count, counts=dict(counts), changed_by_type=dict(changed_by_type),
                candidate_seconds=seconds)


def match_pair(job):
    mode, seed, config = job
    return dict(mode=mode, seed=seed, rows=[play_game(mode, seed, t, config["samples"]) for t in (0, 1)])


def continue_fixed(env, first_action, seed):
    """Privileged LABEL ONLY; original game is not mutated. No actor sees env."""
    sim = env.clone()
    team = sim.players[sim.current]["team"]
    # Same initial random future for every compared action in a replicate.
    rng = random.Random(seed)
    rng.shuffle(sim.deck)
    sim.rng = random.Random(seed ^ 0x7929)
    sim.policy_rng = random.Random(seed ^ 0x1F19)
    sim.step(first_action)
    policy = FixedRuleAgent()
    for _ in range(10000):
        if sim.terminal:
            check_game(sim)
            return outcome(sim, team)
        obs = observation(sim)
        sim.step(policy.choose_action(obs))
    raise RuntimeError("Diagnostic continuation cap exceeded")


def selected_states(seed, keep):
    """Reservoir of tactical nodes on a PURE FIXED reference game.

    Selection occurs before consulting beliefs or rollout outcomes.
    """
    env = Game(seed, ruleset="v0.3")
    policy, rng = FixedRuleAgent(), random.Random(seed ^ 0xA91)
    reservoir, seen = [], 0
    for step in range(10000):
        if env.terminal:
            check_game(env)
            return sorted(reservoir, key=lambda x: x[0])
        obs = observation(env)
        action = policy.choose_action(obs)
        if action["type"] in TACTICAL:
            seen += 1
            slot = len(reservoir) if len(reservoir) < keep else rng.randrange(seen)
            if slot < keep:
                value = (step, env.clone())
                if slot == len(reservoir):
                    reservoir.append(value)
                else:
                    reservoir[slot] = value
        env.step(action)
    raise RuntimeError("Reference game cap exceeded")


def calibration(env, policy):
    physical, analytic = policy.last_beliefs, policy.last_card_beliefs
    rows = []
    if physical is None:
        return rows
    # Truth stays inside this offline harness; only probability/boolean pairs saved.
    for seat, beliefs in physical.card_presence.items():
        actual = card_kind_counts(env.players[seat]["hand"])
        for kind, probability in beliefs.items():
            truth = int(actual[kind] > 0)
            rows.append(dict(category="sampled_presence", p=probability, y=truth))
            rows.append(dict(category="analytic_presence", p=analytic[seat][kind], y=truth))
    for player in env.players:
        if not player["alive"]:
            continue
        rescue = any(p["alive"] and p["team"] == player["team"] and
                     card_kind_counts(p["hand"])["peach"] > 0 for p in env.players)
        rows.append(dict(category="team_has_peach", p=physical.team_rescue[player["seat"]], y=int(rescue)))
    source_kills = card_kind_counts(env.players[env.current]["hand"])["kill"]
    for seat, probability in physical.duel_source_win.items():
        truth = source_kills >= card_kind_counts(env.players[seat]["hand"])["kill"]
        rows.append(dict(category="duel_kill_count", p=probability, y=int(truth)))
    return rows


def diagnose_game(job):
    seed, config = job
    states, predictions = [], []
    for step, env in selected_states(seed, config["nodes_per_game"]):
        obs = observation(env)
        fixed = FixedRuleAgent().choose_action(obs)
        choices, traces, policies = {"fixed": fixed}, {}, {}
        for mode in MODES[1:]:
            policy = ProbabilityFixedAblation(mode, config["samples"], seed * 1009 + step * 7919)
            choices[mode] = policy.choose_action(obs)
            traces[mode] = policy.last_trace
            policies[mode] = policy
        predictions.extend(calibration(env, policies["combined"]))
        changes = [m for m in MODES[1:] if choices[m] != fixed]
        row = dict(step=step, viewer=obs["viewer"], phase=obs["phase"],
                   baseline_type=fixed["type"], choices=choices, traces=traces,
                   own_hand=list(obs["players"][obs["viewer"]]["hand"]),
                   public_hp=[p["hp"] for p in obs["players"]],
                   public_hand_counts=[p["hand_count"] for p in obs["players"]],
                   judgment_areas=obs.get("judgment_areas",{}),
                   comparisons={}, rollout_count=0)
        if changes:
            unique = []
            for action in choices.values():
                if action not in unique:
                    unique.append(action)
            seeds = [seed * 1000003 + step * 1009 + i for i in range(config["rollouts"])]
            results = [[continue_fixed(env, a, s) for s in seeds] for a in unique]
            base = results[unique.index(fixed)]
            for mode in changes:
                result = results[unique.index(choices[mode])]
                delta = [a - b for a, b in zip(result, base)]
                policy = policies[mode]
                row["comparisons"][mode] = dict(
                    baseline_win_rate=sum(base)/len(base), alternative_win_rate=sum(result)/len(result),
                    mean_score_gain=sum(delta)/len(delta), paired_rollout_deltas=delta,
                    monte_carlo_standard_error=(sum((v-sum(delta)/len(delta))**2 for v in delta)
                        / (len(delta)*(len(delta)-1)))**.5 if len(delta)>1 else None,
                    heuristic_baseline=policy.score_action(obs, fixed),
                    heuristic_alternative=policy.score_action(obs, choices[mode]),
                    rejected_types=traces[mode]["rejected_types"])
            row["rollout_count"] = len(unique) * len(seeds)
        states.append(row)
    return dict(seed=seed, states=states, calibration=predictions,
                source_distribution="fixed reference games", privileged_label_only=True)


def summarize(matches, diagnostics, config, complete):
    groups = []
    for mode in MODES:
        blocks = sorted((b for b in matches if b["mode"] == mode), key=lambda b: b["seed"])
        rows = [r for b in blocks for r in b["rows"]]
        values = [sum(r["score"] == 1 for r in b["rows"])/2 for b in blocks]
        if not rows:
            continue
        groups.append(dict(mode=mode, games=len(rows), seed_pairs=len(blocks),
            wins=sum(r["score"] == 1 for r in rows), draws=sum(r["score"] == .5 for r in rows),
            win_rate=sum(values)/len(values), paired_bootstrap95=ci(values),
            candidate_seconds=sum(r["candidate_seconds"] for r in rows),
            counts=dict(sum((Counter(r["counts"]) for r in rows), Counter())),
            changed_by_type=dict(sum((Counter(r["changed_by_type"]) for r in rows), Counter()))))
    differences = []
    for a, b in (("target_only", "combined"), ("gate_only", "combined"), ("fixed", "target_only"),
                 ("fixed", "gate_only"), ("fixed", "combined")):
        left = {r["seed"]: sum(x["score"] == 1 for x in r["rows"])/2 for r in matches if r["mode"] == a}
        right = {r["seed"]: sum(x["score"] == 1 for x in r["rows"])/2 for r in matches if r["mode"] == b}
        delta = [right[s]-left[s] for s in sorted(left.keys() & right.keys())]
        if delta:
            differences.append(dict(reference=a, candidate=b, pairs=len(delta),
                                    win_rate_difference=sum(delta)/len(delta), paired_bootstrap95=ci(delta)))
    diagnostic_summary = []
    for mode in MODES[1:]:
        by_type = defaultdict(list)
        for game in sorted(diagnostics, key=lambda d: d["seed"]):
            per_game = defaultdict(list)
            for row in game["states"]:
                if mode in row["comparisons"]:
                    gain = row["comparisons"][mode]["mean_score_gain"]
                    per_game["all"].append(gain)
                    per_game[row["baseline_type"]].append(gain)
            for kind, gains in per_game.items():
                by_type[kind].append((sum(gains), len(gains)))
        for kind, blocks in sorted(by_type.items()):
            # Ratio-of-sums cluster bootstrap: all sampled states retain weight;
            # resampling unit is reference GAME, not continuation or decision.
            import numpy as np
            arr = np.asarray(blocks, dtype=float)
            rng = np.random.default_rng(193)
            sampled = arr[rng.integers(len(arr), size=(6000, len(arr)))].sum(axis=1)
            interval = np.quantile(sampled[:, 0]/sampled[:, 1], [.025, .975]).tolist()
            diagnostic_summary.append(dict(mode=mode, baseline_type=kind, game_clusters=len(blocks),
                changed_nodes=int(arr[:, 1].sum()), mean_rollout_gain=float(arr[:, 0].sum()/arr[:, 1].sum()),
                game_cluster_bootstrap95=interval if len(blocks)>1 else None,
                uncertainty_note="Game-cluster bootstrap of estimated rollout gains; not a nested rollout bootstrap."))
    predictions = defaultdict(list)
    for game in diagnostics:
        for row in game["calibration"]:
            predictions[row["category"]].append(row)
    quality = {}
    for category, rows in predictions.items():
        bins = []
        for i in range(10):
            selected = [r for r in rows if min(9, int(r["p"]*10)) == i]
            if selected:
                bins.append(dict(n=len(selected), predicted=sum(r["p"] for r in selected)/len(selected),
                                 observed=sum(r["y"] for r in selected)/len(selected)))
        quality[category] = dict(n=len(rows), brier=sum((r["p"]-r["y"])**2 for r in rows)/len(rows), bins=bins)
    return dict(complete=complete, config=config, matches=groups, paired_differences=differences,
                scoring_diagnosis=diagnostic_summary, probability_quality=quality,
                diagnostic_games=len(diagnostics), diagnostic_nodes=sum(len(d["states"]) for d in diagnostics),
                diagnostic_rollouts=sum(r["rollout_count"] for d in diagnostics for r in d["states"]),
                limitations=["No training or tuning. No multiple-comparison adjustment.",
                    "All modes use the same posterior/scorer; this isolates override sites, NOT inference alone.",
                    "Offline labels condition on true current hidden hands and randomized future deck order.",
                    "Labels assume fixed continuation for all seats, NOT optimal play or deployment win probability.",
                    "Diagnostic nodes come from pure-fixed games, not all candidate policy distributions.",
                    "Probability Brier values are descriptive and correlated; do not treat events as independent.",
                    "Diagnostic intervals resample games, not individual rollout trials; per-node MC SE is recorded separately.",
                    "A degenerate interval from sparse clusters does not imply certainty."])


def render(root, summary):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    groups = summary["matches"]
    if groups:
        fig, ax = plt.subplots(figsize=(6.8, 3.8))
        xs, ys = list(range(len(groups))), [r["win_rate"] for r in groups]
        intervals = [r["paired_bootstrap95"] for r in groups]
        ax.errorbar(xs, ys, yerr=[[max(0,y-v[0]) for y,v in zip(ys,intervals)],
                    [max(0,v[1]-y) for y,v in zip(ys,intervals)]], fmt="o", capsize=4)
        ax.set_xticks(xs, [r["mode"].replace("_", " ") for r in groups])
        ax.axhline(.5, color="gray", ls="--", lw=1)
        ax.set(ylabel="Win rate vs fixed", ylim=(0, 1))
        ax.grid(axis="y", alpha=.2); fig.tight_layout()
        for ext in ("png", "pdf"):
            fig.savefig(root/f"win_rates.{ext}", dpi=200)
        plt.close(fig)
    gains = [r for r in summary["scoring_diagnosis"] if r["baseline_type"]=="all"]
    if gains:
        fig,ax=plt.subplots(figsize=(6.,3.7))
        for i,row in enumerate(gains):
            value=row["mean_rollout_gain"]; interval=row["game_cluster_bootstrap95"]
            if interval is None:
                ax.plot(i,value,"o")
            else:
                ax.errorbar(i,value,yerr=[[max(0,value-interval[0])], [max(0,interval[1]-value)]],fmt="o",capsize=4)
        ax.set_xticks(range(len(gains)),[r["mode"].replace("_"," ") for r in gains])
        ax.axhline(0,color="gray",ls="--",lw=1)
        ax.set(ylabel="Offline rollout score gain")
        ax.grid(axis="y",alpha=.2);fig.tight_layout()
        for ext in ("png","pdf"):
            fig.savefig(root/f"scoring_diagnosis.{ext}",dpi=200)
        plt.close(fig)
    if summary["probability_quality"]:
        fig, ax = plt.subplots(figsize=(4.8, 4.2))
        for name, values in summary["probability_quality"].items():
            ax.plot([r["predicted"] for r in values["bins"]],
                    [r["observed"] for r in values["bins"]], "o-", label=name.replace("_", " "))
        ax.plot([0,1],[0,1],"--",color="gray")
        ax.set(xlabel="Predicted probability",ylabel="Observed frequency",xlim=(0,1),ylim=(0,1))
        ax.legend(frameon=False,fontsize=8);fig.tight_layout()
        for ext in ("png", "pdf"):
            fig.savefig(root/f"calibration.{ext}",dpi=200)
        plt.close(fig)


def sources():
    root, files = source_files()
    files[Path(__file__).relative_to(root).as_posix()] = Path(__file__)
    return root, files


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--pairs", type=int, default=200)
    p.add_argument("--seed", type=int, default=98500000)
    p.add_argument("--samples", type=int, default=64)
    p.add_argument("--diagnostic-games", type=int, default=60)
    p.add_argument("--diagnostic-seed", type=int, default=98600000)
    p.add_argument("--nodes-per-game", type=int, default=6)
    p.add_argument("--rollouts", type=int, default=64)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--resume", action="store_true")
    a = p.parse_args()
    if min(a.pairs,a.samples,a.diagnostic_games,a.nodes_per_game,a.rollouts,a.workers) < 1:
        p.error("Budgets and workers must be positive")
    if a.seed < 0 or a.diagnostic_seed < 0 or (a.seed < a.diagnostic_seed+a.diagnostic_games and a.diagnostic_seed < a.seed+a.pairs):
        p.error("Need disjoint nonnegative match/diagnostic seeds")
    config = {k:v for k,v in vars(a).items() if k not in ("out","resume","workers")}
    config.update(ruleset="v0.3", modes=list(MODES), gate_threshold=0., scorer="unchanged joint physical scorer")
    root, files = sources()
    hashes = {n:hashlib.sha256(f.read_bytes()).hexdigest() for n,f in files.items()}
    identity = dict(config=config, source_sha256=hashes)
    out = a.out
    manifest = out/"manifest.json"
    if manifest.exists():
        if not a.resume or json.loads(manifest.read_text(encoding="utf-8")) != identity:
            raise ValueError("Resume needs identical config and sources")
    else:
        if a.resume or (out.exists() and any(out.iterdir())):
            raise ValueError("Choose an empty directory")
        out.mkdir(parents=True,exist_ok=True)
        for n,f in files.items():
            dest=out/"source_snapshot"/n;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(f,dest)
        atomic_json(manifest,identity)
    import msvcrt
    lock=(out/"runner.lock").open("a+b")
    if lock.seek(0,2)==0: lock.write(b"0");lock.flush()
    lock.seek(0);msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
    matches, diagnostics = [], []
    start, last_report = time.perf_counter(), 0.
    def status(state, phase, error=None, active=None):
        atomic_json(out/"status.json",dict(status=state, phase=phase, pid=os.getpid(),
            completed_games=2*len(matches), target_games=a.pairs*len(MODES)*2,
            completed_diagnostic_games=len(diagnostics), target_diagnostic_games=a.diagnostic_games,
            elapsed_session_seconds=time.perf_counter()-start, error=error, active=active or []))
    def report(complete=False):
        nonlocal last_report
        summary=summarize(matches,diagnostics,config,complete)
        atomic_json(out/"summary.json",summary);render(out,summary)
        last_report=time.perf_counter()
    try:
        for phase in ("matches", "diagnostics"):
            jobs=[]
            if phase == "matches":
                for offset in range(a.pairs):
                    order=list(MODES);random.Random(a.seed+offset).shuffle(order)
                    for mode in order:
                        seed=a.seed+offset;path=out/"pairs"/mode/f"{seed}.json"
                        if path.exists():
                            r=json.loads(path.read_text(encoding="utf-8"))
                            if r["seed"]!=seed or r["mode"]!=mode or [x["candidate_team"] for x in r["rows"]]!=[0,1]:
                                raise ValueError("Invalid match checkpoint")
                            matches.append(r)
                        else: jobs.append((match_pair,(mode,seed,config),path))
            else:
                for i in range(a.diagnostic_games):
                    seed=a.diagnostic_seed+i;path=out/"diagnostics"/f"{seed}.json"
                    if path.exists():
                        r=json.loads(path.read_text(encoding="utf-8"))
                        if r["seed"]!=seed or not r["privileged_label_only"]:
                            raise ValueError("Invalid diagnostic checkpoint")
                        diagnostics.append(r)
                    else: jobs.append((diagnose_game,(seed,config),path))
            status("running",phase);report()
            with ProcessPoolExecutor(max_workers=a.workers) as pool:
                pending={};iterator=iter(jobs)
                def refill():
                    while len(pending)<a.workers:
                        job=next(iterator,None)
                        if job is None:break
                        fn,args,path=job;pending[pool.submit(fn,args)]=(args,path)
                refill()
                while pending:
                    done,_=wait(pending,timeout=15,return_when=FIRST_COMPLETED)
                    for future in done:
                        args,path=pending.pop(future);r=future.result();atomic_json(path,r)
                        (matches if phase=="matches" else diagnostics).append(r)
                        print(f"phase={phase} games={len(matches)*2}/{a.pairs*len(MODES)*2} diagnostic_games={len(diagnostics)}/{a.diagnostic_games} checkpoint={path.name}",flush=True)
                    refill();status("running",phase,active=[str(j[1].relative_to(out)) for j in pending.values()])
                    if done and time.perf_counter()-last_report>120:report()
        expected={(m,a.seed+i) for m in MODES for i in range(a.pairs)}
        if {(r["mode"],r["seed"]) for r in matches}!=expected or len(matches)!=len(expected):
            raise AssertionError("Pair coverage mismatch")
        if {r["seed"] for r in diagnostics}!={a.diagnostic_seed+i for i in range(a.diagnostic_games)} or len(diagnostics)!=a.diagnostic_games:
            raise AssertionError("Diagnostic coverage mismatch")
        if {n:hashlib.sha256(f.read_bytes()).hexdigest() for n,f in sources()[1].items()}!=hashes:
            raise AssertionError("Sources changed during run")
        report(True)
        atomic_json(out/"audit.json",dict(passed=True, games=2*len(matches),
            diagnostic_games=len(diagnostics), sources_unchanged=True,
            private_observation_boundary=True,card_conservation=True,privileged_labels_not_used_by_policy=True))
        status("complete","complete")
    except BaseException as exc:
        status("failed",phase,repr(exc));raise
    finally:
        lock.seek(0);msvcrt.locking(lock.fileno(),msvcrt.LK_UNLCK,1);lock.close()


if __name__=="__main__":
    main()
