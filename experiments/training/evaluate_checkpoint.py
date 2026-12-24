"""Evaluate a deployable Actor checkpoint without loading training envs or Critic."""
import argparse
import hashlib
from pathlib import Path
import torch
from sgs2v2.agents.mappo.agent import MAPPOAgent
from .evaluate import evaluate_actor
from .train_mappo import atomic_json


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--pairs',type=int,default=100);p.add_argument('--seed',type=int,default=97000000)
    p.add_argument('--opponent',choices=('balanced','random','aggressive'),default='balanced')
    p.add_argument('--sample-actions',action='store_true');a=p.parse_args()
    if a.out.exists():p.error('Output exists; choose a new report')
    if a.pairs<=0:p.error('pairs must be positive')
    torch.set_num_threads(1);torch.manual_seed(a.seed)
    # Hash a stable local copy to avoid a concurrent atomic checkpoint replacement.
    from tempfile import TemporaryDirectory
    import shutil
    with TemporaryDirectory(prefix='sgs2v2_actor_eval_') as temp:
        copied=Path(temp)/'actor.pt';shutil.copyfile(a.checkpoint,copied)
        digest=hashlib.sha256(copied.read_bytes()).hexdigest()
        agent=MAPPOAgent(copied,deterministic=not a.sample_actions)
        result=evaluate_actor(agent.actor,a.pairs,a.seed,opponent=a.opponent,deterministic=not a.sample_actions)
    a.out.parent.mkdir(parents=True,exist_ok=True)
    atomic_json(a.out,{'checkpoint_sha256':digest,'metadata':agent.metadata,'evaluation':result})
    print(result)


if __name__=='__main__':main()
