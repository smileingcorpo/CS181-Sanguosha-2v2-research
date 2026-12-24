"""Generate probability data with explicit viewer-known cards in hidden hands."""
from __future__ import annotations
import argparse
from collections import Counter
import json
from pathlib import Path
from typing import Any
from sgs2v2.inference.private_card_knowledge import known_cards_by_seat, condition_hypergeometric_belief
from experiments.data.generate_probability_samples import unseen_counts, probability_at_least_one, BELIEF_TYPES
from sgs2v2.engine import Game


def make_records(game: Game, episode: int, decision: int) -> tuple[dict[str, Any], dict[str, Any]]:
    viewer=game.current
    obs=game.observe(viewer)
    visible_log=obs.pop("log")
    known=known_cards_by_seat(visible_log,viewer)
    hand_sizes={p["seat"]:p["hand_count"] for p in obs["players"] if p["seat"]!=viewer and p["alive"]}
    unseen=unseen_counts(game,viewer)
    total=sum(unseen.values())
    # Historical baseline: ignores known identities inside other players' hands.
    # v2 conditioned estimate uses only information visible to the viewer.
    opponent_beliefs=[]; truths=[]
    for player in game.players:
        seat=player["seat"]
        if not player["alive"] or player["team"]==game.players[viewer]["team"]: continue
        size=len(player["hand"])
        base={c:probability_at_least_one(total,unseen[c],size) for c in BELIEF_TYPES}
        conditioned={c:condition_hypergeometric_belief(unseen,hand_sizes,known,seat,c) for c in BELIEF_TYPES}
        opponent_beliefs.append({"seat":seat,"hand_size":size,"belief_v1":base,"belief_known_cards":conditioned})
        truths.append({"seat":seat,"hand":dict(Counter(player["hand"])),"has_dodge":"dodge" in player["hand"],"has_peach":"peach" in player["hand"]})
    sid=f"{episode}:{decision}"
    policy={"schema_version":3,"sample_id":sid,"episode_id":episode,"decision_index":decision,"viewer":viewer,"team":game.players[viewer]["team"],"observation":obs,"unseen_card_counts":unseen,"unseen_total":total,"known_cards_by_seat":known,"opponent_beliefs":opponent_beliefs,"behavior_policy":"uniform_random_legal_action_v0","chosen_action":None,"terminal_reward":None}
    audit={"schema_version":3,"sample_id":sid,"hidden_opponent_hands":truths,"note":"AUDIT ONLY: never provide this file to an acting policy."}
    return policy,audit


def generate(games:int,seed:int,out:Path,audit_out:Path)->dict[str,Any]:
    out.parent.mkdir(parents=True,exist_ok=True);audit_out.parent.mkdir(parents=True,exist_ok=True)
    counts=Counter();turns=[];samples=0
    with out.open('w',encoding='utf-8') as pf,audit_out.open('w',encoding='utf-8') as af:
        for i in range(games):
            game=Game(seed=seed+i); episode=[]; d=0
            while not game.terminal:
                legal=game.legal_actions()
                if not legal: raise RuntimeError(f'No legal action at {game.phase}, seat={game.current}')
                pr,ar=make_records(game,i,d)
                action=game.policy_rng.choice(legal);pr['chosen_action']=action
                episode.append((pr,ar));game.step(action);d+=1
            team0=0 if game.winner is None else (1 if game.winner==0 else -1)
            for pr,ar in episode:
                pr['terminal_reward']=team0 if pr['team']==0 else -team0
                pf.write(json.dumps(pr,ensure_ascii=False,separators=(',',':'))+'\n')
                af.write(json.dumps(ar,ensure_ascii=False,separators=(',',':'))+'\n')
            samples+=d;turns.append(game.turn_count);counts['draw' if game.winner is None else f'team_{game.winner}_wins']+=1
    return {'games':games,'seed_start':seed,'decision_samples':samples,'results':dict(counts),'average_turns':sum(turns)/len(turns) if turns else 0,'policy_data':str(out),'audit_labels':str(audit_out)}


def main()->None:
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--games',type=int,default=10);ap.add_argument('--seed',type=int,default=10001)
    ap.add_argument('--out',type=Path,default=Path('generated_data/probability_policy_v3.jsonl'))
    ap.add_argument('--audit-out',type=Path,default=Path('generated_data/probability_audit_v3.jsonl'))
    args=ap.parse_args();print(json.dumps(generate(args.games,args.seed,args.out,args.audit_out),ensure_ascii=False,indent=2))
if __name__=='__main__':main()

