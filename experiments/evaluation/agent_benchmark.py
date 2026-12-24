"""Paired-seat evaluation for the 2v2 heuristic agent."""
from __future__ import annotations
import argparse, json, math, random
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from typing import Any
from sgs2v2.agents.probability.agent import AgentParams, HeuristicAgent
from sgs2v2.engine import Game

_DEFAULT_OPPONENT_CALIBRATOR = object()

OPPONENT_PROFILES = {
    "weak": AgentParams(kill_damage=1.2, low_hp_bonus=1.3, kill_finish_bonus=1.0,
        forced_dodge_value=0.2, dodge_damage=2.0, hand_disruption=0.35, steal_gain=0.3),
    "balanced": AgentParams(),
    "aggressive": AgentParams(kill_damage=3.1, low_hp_bonus=4.2, kill_finish_bonus=5.0,
        forced_dodge_value=1.4, dodge_damage=2.8, hand_disruption=1.1, steal_gain=1.2),
    "defensive": AgentParams(kill_damage=1.8, low_hp_bonus=3.2, kill_finish_bonus=2.0,
        forced_dodge_value=0.7, dodge_damage=3.8, conserve_dodge=0.05,
        peach_heal=2.1, peach_critical_bonus=3.4, hand_disruption=0.65),
}


def _play(seed: int, candidate_team: int, params: AgentParams, opponent: str,
          calibrator: dict | None = None, opponent_calibrator=_DEFAULT_OPPONENT_CALIBRATOR) -> tuple[float, dict, int, Counter]:
    game=Game(seed); candidate=HeuristicAgent(params,calibrator)
    if opponent_calibrator is _DEFAULT_OPPONENT_CALIBRATOR: opponent_calibrator=calibrator
    rival=HeuristicAgent(OPPONENT_PROFILES[opponent],opponent_calibrator) if opponent!="random" else None
    action_counts=Counter(); decisions=0
    while not game.terminal:
        seat=game.current;team=game.players[seat]["team"];obs=game.observe(seat)
        if team==candidate_team:
            action=candidate.choose_action(obs);action_counts[action["type"]]+=1
        elif rival is not None:
            action=rival.choose_action(obs)
        else:
            action=game.policy_rng.choice(game.legal_actions())
        if action not in game.legal_actions():raise AssertionError(f"illegal action {action}")
        game.step(action);decisions+=1
        if decisions>10000:raise RuntimeError("decision cap exceeded")
    score=0.5 if game.winner is None else float(game.winner==candidate_team)
    hp={team:sum(p["hp"] for p in game.players if p["alive"] and p["team"]==team) for team in (0,1)}
    return score,{"winner":game.winner,"hp_margin":hp[candidate_team]-hp[1-candidate_team]},game.turn_count,action_counts


def evaluate(params: AgentParams, opponent: str="random", games_per_side: int=100,
             seed: int=50000, calibrator: dict | None=None, opponent_calibrator=_DEFAULT_OPPONENT_CALIBRATOR) -> dict:
    if games_per_side<=0:raise ValueError("games_per_side must be positive")
    scores=[];side_scores={0:[],1:[]};turns=[];margins=[];actions=Counter()
    for i in range(games_per_side):
        for team in (0,1):
            score,meta,n,counts=_play(seed+i,team,params,opponent,calibrator,opponent_calibrator)
            scores.append(score);side_scores[team].append(score);turns.append(n);margins.append(meta["hp_margin"]);actions.update(counts)
    n=len(scores);mean=sum(scores)/n
    # Bootstrap on paired seed blocks (average of the two seat assignments).
    blocks=[(side_scores[0][i]+side_scores[1][i])/2 for i in range(games_per_side)]
    rng=random.Random(seed+91237);boot=[]
    for _ in range(3000):boot.append(sum(rng.choice(blocks) for _ in blocks)/len(blocks))
    boot.sort()
    return {"opponent":opponent,"games_per_side":games_per_side,"games":n,"seed_start":seed,
        "score_rate":mean,"paired_seed_score_95_ci":[boot[int(.025*len(boot))],boot[min(len(boot)-1,int(.975*len(boot)))]],
        "team0_score_rate":sum(side_scores[0])/games_per_side,"team1_score_rate":sum(side_scores[1])/games_per_side,
        "average_turns":sum(turns)/n,"average_terminal_hp_margin":sum(margins)/n,
        "candidate_actions":dict(actions),"parameters":asdict(params)}


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument("--opponent",choices=("random",*OPPONENT_PROFILES),default="random")
    ap.add_argument("--games-per-side",type=int,default=100);ap.add_argument("--seed",type=int,default=50000)
    ap.add_argument("--calibrator",type=Path);ap.add_argument("--out",type=Path)
    a=ap.parse_args();model=json.loads(a.calibrator.read_text(encoding="utf-8")) if a.calibrator else None
    report=evaluate(AgentParams(),a.opponent,a.games_per_side,a.seed,model)
    rendered=json.dumps(report,ensure_ascii=False,indent=2)
    if a.out:a.out.parent.mkdir(parents=True,exist_ok=True);a.out.write_text(rendered+"\n",encoding="utf-8")
    print(rendered)

if __name__=="__main__":main()

