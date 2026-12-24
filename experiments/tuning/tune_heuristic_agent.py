"""Small paired-seed parameter sweep across random and heuristic opponents."""
from __future__ import annotations
import argparse,json,random
from dataclasses import asdict
from pathlib import Path
from sgs2v2.agents.probability.agent import AgentParams
from experiments.evaluation.agent_benchmark import evaluate


def candidates():
    base=asdict(AgentParams());items=[("baseline",base)]
    edits=[
      ("kill_more",{"kill_damage":2.8,"low_hp_bonus":3.8,"kill_finish_bonus":4.5,"forced_dodge_value":1.35}),
      ("kill_cautious",{"kill_damage":1.5,"low_hp_bonus":2.0,"kill_finish_bonus":2.0,"forced_dodge_value":0.55}),
      ("dodge_conserve",{"dodge_damage":2.0,"conserve_dodge":1.0,"risk_aversion":0.8}),
      ("dodge_spend",{"dodge_damage":3.8,"conserve_dodge":0.0,"risk_aversion":1.4}),
      ("draw_focus",{"draw_card_value":1.9,"draw2_bonus":0.8}),
      ("disruption_focus",{"hand_disruption":1.5,"steal_gain":1.6}),
      ("equip_focus",{"equip_weapon":2.0,"equip_offhorse":1.6,"equip_defhorse":1.6}),
      ("peach_conserve",{"peach_heal":1.2,"peach_critical_bonus":3.6}),
      ("mixed_fast",{"kill_damage":2.6,"low_hp_bonus":3.4,"draw_card_value":1.7,"hand_disruption":1.1}),
      ("mixed_safe",{"kill_damage":1.8,"dodge_damage":3.3,"conserve_dodge":0.1,"peach_critical_bonus":3.1}),
      ("low_disruption",{"hand_disruption":0.3,"steal_gain":0.3,"draw_card_value":1.6}),
    ]
    for name,patch in edits:
        p={**base,**patch};items.append((name,p))
    return [(n,AgentParams(**p)) for n,p in items]


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument("--games-per-side",type=int,default=15)
    ap.add_argument("--seed",type=int,default=60000);ap.add_argument("--calibrator",type=Path,required=True)
    ap.add_argument("--out",type=Path,required=True);a=ap.parse_args()
    model=json.loads(a.calibrator.read_text(encoding="utf-8"));profiles=("random","weak","aggressive","defensive")
    results=[]
    for name,params in candidates():
        by={profile:evaluate(params,profile,a.games_per_side,a.seed,model) for profile in profiles}
        # Opponent-balanced score; tie-break by average terminal HP margin, then quicker games.
        fitness=sum(by[x]["score_rate"] for x in profiles)/len(profiles)
        margin=sum(by[x]["average_terminal_hp_margin"] for x in profiles)/len(profiles)
        turns=sum(by[x]["average_turns"] for x in profiles)/len(profiles)
        results.append({"name":name,"fitness":fitness,"mean_hp_margin":margin,"mean_turns":turns,
                        "parameters":params.__dict__,"opponents":by})
        print(f"{name}: balanced_score={fitness:.4f} hp_margin={margin:.3f} turns={turns:.2f}",flush=True)
    results.sort(key=lambda x:(x["fitness"],x["mean_hp_margin"],-x["mean_turns"]),reverse=True)
    report={"training_seed_start":a.seed,"games_per_side_per_opponent":a.games_per_side,
            "opponents":list(profiles),"ranking":[{"name":r["name"],"fitness":r["fitness"],
            "mean_hp_margin":r["mean_hp_margin"],"mean_turns":r["mean_turns"],"parameters":r["parameters"]} for r in results],
            "full_results":results,"selection_rule":"maximize mean score rate across opponent profiles; tie-break terminal HP margin then shorter games"}
    a.out.parent.mkdir(parents=True,exist_ok=True);a.out.write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print("winner",json.dumps(report["ranking"][0],ensure_ascii=False),flush=True)

if __name__=="__main__":main()
