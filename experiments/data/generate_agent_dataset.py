"""Generate held-out policy snapshots from the deployed heuristic agent."""
from __future__ import annotations
import argparse,json
from collections import Counter
from pathlib import Path
from sgs2v2.agents.probability.agent import HeuristicAgent
from experiments.data.generate_probability_samples_v3 import make_records
from sgs2v2.engine import Game


def generate(games:int,seed:int,policy_path:Path,audit_path:Path,calibrator_path:Path):
    model=json.loads(calibrator_path.read_text(encoding="utf-8"));agent=HeuristicAgent(calibrator=model)
    policy_path.parent.mkdir(parents=True,exist_ok=True);audit_path.parent.mkdir(parents=True,exist_ok=True)
    results=Counter();total=0;turns=[];action_counts=Counter()
    with policy_path.open("w",encoding="utf-8") as pf,audit_path.open("w",encoding="utf-8") as af:
        for i in range(games):
            game=Game(seed+i);episode=[];d=0
            while not game.terminal:
                obs=game.observe(game.current)
                p,a=make_records(game,i,d)
                action=agent.choose_action(obs);p["chosen_action"]=action;p["behavior_policy"]="all_card_calibrated_heuristic_v1"
                action_counts[action["type"]]+=1;episode.append((p,a));game.step(action);d+=1
                if d>10000:raise RuntimeError("decision cap exceeded")
            reward=0 if game.winner is None else (1 if game.winner==0 else -1)
            for p,a in episode:
                p["terminal_reward"]=reward if p["team"]==0 else -reward
                pf.write(json.dumps(p,ensure_ascii=False,separators=(",",":"))+"\n")
                af.write(json.dumps(a,ensure_ascii=False,separators=(",",":"))+"\n")
            results["draw" if game.winner is None else f"team_{game.winner}_wins"]+=1
            turns.append(game.turn_count);total+=d
            if (i+1)%50==0:print(f"generated {i+1}/{games} games decisions={total}",flush=True)
    return {"games":games,"seed_start":seed,"decision_samples":total,"results":dict(results),
            "average_turns":sum(turns)/len(turns),"action_counts":dict(action_counts),
            "policy_data":str(policy_path),"audit_data":str(audit_path)}


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument("--games",type=int,default=200);ap.add_argument("--seed",type=int,default=80000)
    ap.add_argument("--policy-out",type=Path,default=Path("generated_data/agent_policy_heldout.jsonl"))
    ap.add_argument("--audit-out",type=Path,default=Path("generated_data/agent_audit_heldout.jsonl"))
    ap.add_argument("--calibrator",type=Path,default=Path("generated_data/probability_calibrator_all_cards.json"))
    ap.add_argument("--report-out",type=Path,default=Path("generated_data/agent_selfplay_generation.json"))
    a=ap.parse_args();report=generate(a.games,a.seed,a.policy_out,a.audit_out,a.calibrator)
    a.report_out.parent.mkdir(parents=True,exist_ok=True);a.report_out.write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(report,ensure_ascii=False,indent=2))

if __name__=="__main__":main()

