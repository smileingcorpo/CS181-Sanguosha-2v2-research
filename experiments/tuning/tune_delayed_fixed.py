"""Disjoint screen/validation/test tuning for delayed-card heuristic scores.

No inference/engine/fixed-baseline changes; no privileged labels used. An entire
seat-swapped game pair is checkpointed atomically. Selection precedes blind test.
"""
from __future__ import annotations
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
from dataclasses import asdict, replace
import hashlib
import json
from pathlib import Path
import os
import random
import shutil
import time

from experiments.evaluation.expanded_baselines import atomic_json, source_files
from experiments.evaluation.probability_fixed_diagnosis import ci, observation, check_game, outcome
from sgs2v2.engine import Game
from sgs2v2.agents.baselines.fixed import FixedRuleAgent
from sgs2v2.agents.probability.tuned_fixed import DelayedScoreParams, TunedProbabilityFixedAgent

DEFAULT = asdict(DelayedScoreParams())
SUPPLY_GRID = (1.25, 1.65, 2.05, 2.45, 2.85)
INDULGENCE_GRID = (1.6, 2., 2.4)
LIGHTNING_GRID = (.25, .75, 1.25)


def group(name, params=None, opponent=None, fixed=False):
    return dict(id=name, params=None if fixed else dict(DEFAULT if params is None else params),
                opponent=None if opponent is None else dict(opponent))


def gain_plan():
    return [group(f"supply_{x:.2f}", dict(DEFAULT, supply_gain=x)) for x in SUPPLY_GRID]


def delayed_plan(combined):
    return [group(f"ind_{a:.2f}_light_{b:.2f}",dict(combined,indulgence_gain=a,lightning_cost=b))
            for a in INDULGENCE_GRID for b in LIGHTNING_GRID]


def make_agent(params, samples, seed):
    return FixedRuleAgent() if params is None else TunedProbabilityFixedAgent(DelayedScoreParams(**params), samples, seed)


def run_game(g, seed, team, samples):
    env=Game(seed,ruleset="v0.3")
    agents={p["seat"]:make_agent(g["params"] if p["team"]==team else g["opponent"],
                 samples,seed*1009+p["seat"]*7919) for p in env.players}
    counts, uses, rejected, overrides, examples = Counter(), Counter(), Counter(), Counter(), []
    seconds=0.
    for step in range(10000):
        if env.terminal:break
        obs=observation(env);seat=env.current;agent=agents[seat]
        start=time.perf_counter();action=agent.choose_action(obs);elapsed=time.perf_counter()-start
        if action not in obs["legal_actions"]:raise AssertionError("Illegal action")
        if env.players[seat]["team"]==team:
            seconds+=elapsed;counts["decisions"]+=1;uses[action["type"]]+=1
            trace=getattr(agent,"last_trace",None)
            if trace:
                counts["overrides"]+=trace["changed"]
                rejected.update(trace["rejected_types"])
                if trace["changed"]:
                    overrides[trace["fixed"]["type"]]+=1
                    if len(examples)<2:
                        examples.append(dict(step=step,trace=trace,
                            hand=list(obs["players"][seat]["hand"]),hp=obs["players"][seat]["hp"]))
        env.step(action)
    if not env.terminal:raise RuntimeError("Decision cap exceeded")
    check_game(env)
    return dict(seed=seed,candidate_team=team,score=outcome(env,team),turns=env.turn_count,
                seconds=seconds,counts=dict(counts),uses=dict(uses),rejected=dict(rejected),
                overrides=dict(overrides),examples=examples)


def run_pair(job):
    g,seed,samples=job
    return dict(group=g["id"],seed=seed,rows=[run_game(g,seed,t,samples) for t in (0,1)])


def audit_pair(record,g,seed):
    if record["group"]!=g["id"] or record["seed"]!=seed or len(record["rows"])!=2:
        raise ValueError("Invalid pair identity")
    if [r["candidate_team"] for r in record["rows"]]!=[0,1]:
        raise ValueError("Invalid pair seats")
    if any(r["seed"]!=seed or r["score"] not in (0.,.5,1.) for r in record["rows"]):
        raise ValueError("Invalid pair outcomes")


def summarize(records,plan,complete):
    output=[]
    for g in plan:
        blocks=sorted((r for r in records if r["group"]==g["id"]),key=lambda r:r["seed"])
        if not blocks:continue
        rows=[row for r in blocks for row in r["rows"]]
        win=[sum(row["score"]==1. for row in r["rows"])/2 for r in blocks]
        score=[sum(row["score"] for row in r["rows"])/2 for r in blocks]
        counters={k:dict(sum((Counter(r[k]) for r in rows),Counter()))
                  for k in ("counts","uses","rejected","overrides")}
        output.append(dict(**g,pairs=len(blocks),games=len(rows),wins=sum(r["score"]==1. for r in rows),
            draws=sum(r["score"]==.5 for r in rows),win_rate=sum(win)/len(win),
            score_rate=sum(score)/len(score),paired_bootstrap95=ci(win),
            candidate_seconds=sum(r["seconds"] for r in rows),**counters))
    deltas=[]
    reference_ids=[name for name in ("original","combined") if any(g["id"]==name for g in plan)]
    for name in reference_ids:
        ref={r["seed"]:sum(x["score"]==1. for x in r["rows"])/2 for r in records if r["group"]==name}
        for g in plan:
            if g["id"]==name or g["opponent"] is not None:continue
            other={r["seed"]:sum(x["score"]==1. for x in r["rows"])/2 for r in records if r["group"]==g["id"]}
            values=[other[s]-ref[s] for s in sorted(other.keys() & ref.keys())]
            if values:deltas.append(dict(reference=name,candidate=g["id"],pairs=len(values),
                win_rate_difference=sum(values)/len(values),paired_bootstrap95=ci(values)))
    return dict(complete=complete,groups=output,paired_differences=deltas,
        note="Intervals resample whole swapped-team seed blocks. Exploratory, no multiplicity adjustment. Not time matched.")


def rank(records,plan):
    """Win rate is predeclared primary objective; ties prefer original parameters."""
    def key(g):
        rows=[x for r in records if r["group"]==g["id"] for x in r["rows"]]
        rate=sum(x["score"]==1. for x in rows)/len(rows)
        distance=sum(abs(float(g["params"][k])-float(DEFAULT[k])) for k in DEFAULT)
        return (-rate,distance,g["id"])
    return sorted(plan,key=key)


def final_plan(gain,extended):
    cost=dict(DEFAULT,supply_overflow=True)
    combined=dict(gain,supply_overflow=True)
    return [group("fixed",fixed=True),group("original"),group("cost_only",cost),
            group("gain_only",gain),group("combined",combined),group("extended",extended),
            group("extended_vs_original",extended,DEFAULT)]


def sources():
    root,files=source_files()
    for relative in (Path(__file__).relative_to(root).as_posix(),
                     "experiments/evaluation/probability_fixed_diagnosis.py"):
        files[relative]=root/relative
    return root,files


def render(out,report):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    groups=report["groups"]
    if not groups:return
    # Shared fixed-opponent comparison and a separately labelled direct match.
    fig,ax=plt.subplots(figsize=(9,4.2))
    for i,g in enumerate(groups):
        y=g["win_rate"];lo,hi=g["paired_bootstrap95"]
        ax.errorbar(i,y,yerr=[[max(0,y-lo)],[max(0,hi-y)]],fmt="o",capsize=4)
    ax.set_xticks(range(len(groups)),[g["id"].replace("_","\n") for g in groups],fontsize=9)
    ax.set(ylabel="Candidate win rate",ylim=(0,1))
    ax.axhline(.5,color="gray",ls="--",lw=1);ax.grid(axis="y",alpha=.2)
    fig.tight_layout()
    for ext in ("png","pdf"):fig.savefig(out/f"win_rates.{ext}",dpi=200)
    plt.close(fig)


def seed_ranges(config):
    # Four disjoint allocation blocks; never use earlier diagnosis/test seeds.
    offset=config.get("seed_offset",0)
    return [(99000000+offset,config["gain_pairs"]),(99100000+offset,config["delayed_pairs"]),
            (99200000+offset,config["validation_pairs"]),(99300000+offset,config["test_pairs"])]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--samples",type=int,default=64)
    p.add_argument("--seed-offset",type=int,default=0)
    p.add_argument("--gain-pairs",type=int,default=100)
    p.add_argument("--delayed-pairs",type=int,default=80)
    p.add_argument("--validation-pairs",type=int,default=160)
    p.add_argument("--test-pairs",type=int,default=400)
    p.add_argument("--workers",type=int,default=4)
    p.add_argument("--resume",action="store_true")
    a=p.parse_args()
    budgets=(a.samples,a.gain_pairs,a.delayed_pairs,a.validation_pairs,a.test_pairs,a.workers)
    if min(budgets)<1 or max(budgets[1:5])>=100000 or a.seed_offset<0:p.error("Positive bounded budgets required")
    config={k:v for k,v in vars(a).items() if k not in ("out","resume","workers")}
    config.update(ruleset="v0.3",default=DEFAULT,supply_grid=list(SUPPLY_GRID),
        indulgence_grid=list(INDULGENCE_GRID),lightning_grid=list(LIGHTNING_GRID),
        top_k=3,objective="win_rate",tie_break="closest to original parameters, then id")
    config["seed_ranges"]=seed_ranges(config)
    root,files=sources();hashes={n:hashlib.sha256(f.read_bytes()).hexdigest() for n,f in files.items()}
    identity=dict(config=config,source_sha256=hashes)
    out=a.out;manifest=out/"manifest.json"
    # JSON normalizes tuple ranges to lists before identity comparisons.
    identity=json.loads(json.dumps(identity))
    if manifest.exists():
        if not a.resume or json.loads(manifest.read_text(encoding="utf-8"))!=identity:
            raise ValueError("Resume requires matching sources and configuration")
    else:
        if a.resume or (out.exists() and any(out.iterdir())):raise ValueError("Need empty output directory")
        for n,f in files.items():
            dest=out/"source_snapshot"/n;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(f,dest)
        atomic_json(manifest,identity)
    import msvcrt
    lock=(out/"runner.lock").open("a+b")
    if lock.seek(0,2)==0:lock.write(b"0");lock.flush()
    lock.seek(0);msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
    started=time.perf_counter();stage="initialization";completed={};session_games=0
    def status(state,done=0,target=0,error=None,active=None):
        atomic_json(out/"status.json",dict(status=state,stage=stage,pid=os.getpid(),
            completed_games_in_stage=done,target_games_in_stage=target,
            completed_stages=completed,elapsed_session_seconds=time.perf_counter()-started,
            error=error,active=active or []))
    def stage_run(name,plan,start,pairs):
        nonlocal stage,session_games
        stage=name;folder=out/name
        declaration=dict(groups=plan,seed_start=start,pairs=pairs,samples=a.samples)
        path=folder/"design.json"
        if path.exists() and json.loads(path.read_text(encoding="utf-8"))!=declaration:
            raise ValueError("Stage design changed")
        atomic_json(path,declaration)
        records=[];jobs=[]
        for i in range(pairs):
            order=list(plan);random.Random(start+i).shuffle(order)
            for g in order:
                seed=start+i;path=folder/"pairs"/g["id"]/f"{seed}.json"
                if path.exists():
                    record=json.loads(path.read_text(encoding="utf-8"));audit_pair(record,g,seed);records.append(record)
                else:jobs.append((g,seed,path))
        target=len(plan)*pairs*2;last_report=time.perf_counter()
        status("running",2*len(records),target)
        with ProcessPoolExecutor(max_workers=a.workers) as pool:
            pending={};iterator=iter(jobs)
            def refill():
                while len(pending)<a.workers:
                    job=next(iterator,None)
                    if job is None:break
                    g,seed,path=job;pending[pool.submit(run_pair,(g,seed,a.samples))]=job
            refill()
            while pending:
                done,_=wait(pending,timeout=15,return_when=FIRST_COMPLETED)
                for f in done:
                    g,seed,path=pending.pop(f);r=f.result();audit_pair(r,g,seed);atomic_json(path,r);records.append(r)
                    session_games+=2
                    if len(records)%10==0 or 2*len(records)==target:
                        print(f"stage={stage} games={2*len(records)}/{target}",flush=True)
                refill();status("running",2*len(records),target,active=[f"{g['id']}:{seed}" for g,seed,_ in pending.values()])
                if done and time.perf_counter()-last_report>120:
                    report=summarize(records,plan,False);atomic_json(folder/"summary.json",report)
                    last_report=time.perf_counter()
        expected={(g["id"],start+i) for g in plan for i in range(pairs)}
        if {(r["group"],r["seed"]) for r in records}!=expected or len(records)!=len(expected):
            raise AssertionError("Pair coverage mismatch")
        report=summarize(records,plan,True);atomic_json(folder/"summary.json",report);render(folder,report)
        completed[name]=dict(games=target,groups=len(plan),pairs_per_group=pairs)
        status("running",target,target)
        return records
    def selection(name,value):
        path=out/name
        if path.exists() and json.loads(path.read_text(encoding="utf-8"))!=value:
            raise AssertionError("Frozen selection mismatch")
        atomic_json(path,value)
    try:
        split_seeds=[s for s,_ in seed_ranges(config)]
        records=stage_run("supply_screen",gain_plan(),split_seeds[0],a.gain_pairs)
        ranked=rank(records,gain_plan());gain=ranked[0]["params"]
        selection("supply_selection.json",dict(selected=gain,ranking=[g["id"] for g in ranked],
                  source="supply_screen only; blind test unseen"))
        combined=dict(gain,supply_overflow=True)
        plan=delayed_plan(combined)
        records=stage_run("delayed_screen",plan,split_seeds[1],a.delayed_pairs)
        finalists=rank(records,plan)[:3]
        # Explicit control allows choosing NOT to alter indulgence/lightning.
        validation=[group("combined",combined)]+[dict(g,id="finalist_"+g["id"]) for g in finalists]
        selection("validation_candidates.json",dict(groups=validation,source="delayed_screen only"))
        records=stage_run("validation",validation,split_seeds[2],a.validation_pairs)
        ranked=rank(records,validation);extended=ranked[0]["params"]
        locked=dict(gain=gain,combined=combined,extended=extended,
                    selected_validation_id=ranked[0]["id"],ranking=[g["id"] for g in ranked],
                    selection_source="validation only; blind test not consulted")
        selection("frozen_selection.json",locked)
        # This file MUST exist before the first blind-test game is submitted.
        plan=final_plan(gain,extended)
        records=stage_run("blind_test",plan,split_seeds[3],a.test_pairs)
        if {n:hashlib.sha256(f.read_bytes()).hexdigest() for n,f in sources()[1].items()}!=hashes:
            raise AssertionError("Sources changed during run")
        report=summarize(records,plan,True);report["frozen_selection"]=locked
        atomic_json(out/"summary.json",report)
        atomic_json(out/"audit.json",dict(passed=True,sources_unchanged=True,
            disjoint_splits=True,selection_frozen_before_test=True,card_conservation=True,
            private_observation_boundary=True,no_privileged_labels_used=True,stages=completed))
        atomic_json(out/"selected_agent.json",dict(agent_class="sgs2v2.agents.probability.tuned_fixed.TunedProbabilityFixedAgent",
            score_params=extended,samples=a.samples,selection_source="validation; not reselected after blind test"))
        lines=["# Delayed-card tuning: blind test", "", "Selected using disjoint screening/validation seeds. No test reselection.", "",
               "| Candidate | Opponent | Games | Win rate | Paired 95% CI |", "|---|---|---:|---:|---:|"]
        for g in report["groups"]:
            low,high=g["paired_bootstrap95"]
            lines.append(f"| {g['id']} | {'original' if g['opponent'] is not None else 'fixed'} | {g['games']} | {100*g['win_rate']:.2f}% | {100*low:.2f}% to {100*high:.2f}% |")
        lines.extend(["", "Fixed self-play is a pipeline check, not an independent uncertain 50% estimate.",
                      "Exploratory intervals: swapped-seed block bootstrap, no multiplicity correction; no time matching.",
                      "All scores remain heuristic, not guaranteed win-probability estimates. Tuned against one fixed opponent.",
                      "Agent export records the validation selection even if its blind-test score disappoints."])
        (out/"RESULTS.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
        stage="complete";status("complete")
    except BaseException as exc:
        status("failed",error=repr(exc));raise
    finally:
        lock.seek(0);msvcrt.locking(lock.fileno(),msvcrt.LK_UNLCK,1);lock.close()


if __name__=="__main__":main()
