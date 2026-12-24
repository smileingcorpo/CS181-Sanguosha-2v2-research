"""Fixed-rule imitation on whole disjoint v0.3 games, phase-balanced batches.

Independent actors and optimizers per seed. Checkpoint after every epoch. The
teacher sees only its legal observation; no global Critic inputs in this data.
"""
from collections import Counter
import argparse
from pathlib import Path
import hashlib
import json
import time
import numpy as np
import torch

from sgs2v2.engine import Game
from sgs2v2.agents.baselines.fixed import FixedRuleAgent
from sgs2v2.agents.baselines.random import RandomAgent
from sgs2v2.agents.mappo.features import codec_for_version
from sgs2v2.agents.mappo.networks import Actor,distribution
from experiments.training.train_mappo import atomic_json,atomic_torch,source_hashes

CODEC=codec_for_version(3)


def generate(games,seed,path):
    identity=dict(games=games,seed_start=seed,ruleset='v0.3',teacher='unchanged FixedRuleAgent',feature_version=3)
    if path.exists():
        data=torch.load(path,weights_only=True)
        if data['identity']!=identity:raise ValueError('Dataset identity changed')
        return data
    teacher=FixedRuleAgent();observations=[];actions=[];labels=[];sizes=[];phases=[]
    for i in range(games):
        env=Game(seed+i,ruleset='v0.3');random=RandomAgent(seed+i)
        for step in range(10000):
            if env.terminal:break
            obs=env.observe(env.current);legal=obs['legal_actions']
            if any(p['hand'] is not None for p in obs['players'] if p['seat']!=obs['viewer']):
                raise AssertionError('Private information leak')
            target=teacher.choose_action(obs)
            if len(legal)>1:
                observations.append(CODEC.encode_observation(obs))
                features=CODEC.encode_actions(obs);actions.append(features);sizes.append(len(features))
                labels.append(legal.index(target));phases.append(CODEC.PHASES.index(obs['phase']))
            # Off-policy state diversity, not off-policy PPO training.
            action=random.choose_action(obs) if i%3 and env.players[env.current]['team']!=i%2 else target
            env.step(action)
        if not env.terminal:raise RuntimeError('Demonstration decision cap')
        if (i+1)%200==0:print(f'demos={i+1}/{games} rows={len(labels)}',flush=True)
    if not labels:raise ValueError('No nontrivial demonstration decisions')
    data=dict(identity=identity,observations=torch.from_numpy(np.stack(observations)),
              actions=torch.from_numpy(np.concatenate(actions)),offsets=torch.tensor(np.cumsum([0]+sizes)),
              labels=torch.tensor(labels),phases=torch.tensor(phases))
    atomic_torch(path,data)
    return data


def batch(data,ids):
    offsets=data['offsets']
    return data['observations'][ids].numpy(),[data['actions'][int(offsets[i]):int(offsets[i+1])].numpy() for i in ids]


@torch.no_grad()
def accuracy(actor,data):
    totals=Counter();correct=Counter();loss=0.
    for start in range(0,len(data['labels']),256):
        ids=np.arange(start,min(start+256,len(data['labels'])))
        o,a=batch(data,ids);d=distribution(actor,o,a);truth=data['labels'][ids]
        loss+=float(-d.log_prob(truth).sum())
        for phase,right in zip(data['phases'][ids].tolist(),(d.logits.argmax(-1)==truth).tolist()):
            totals[phase]+=1;correct[phase]+=right
    rates={CODEC.PHASES[k]:correct[k]/n for k,n in totals.items()}
    return dict(accuracy=sum(correct.values())/sum(totals.values()),macro_phase_accuracy=float(np.mean(list(rates.values()))),
                phase_accuracy=rates,cross_entropy=loss/sum(totals.values()))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,required=True);p.add_argument('--games',type=int,default=2000)
    p.add_argument('--validation-games',type=int,default=200);p.add_argument('--epochs',type=int,default=12)
    p.add_argument('--seeds',nargs='+',type=int,default=[733,811,907]);p.add_argument('--batches',type=int,default=200)
    p.add_argument('--seed-offset',type=int,default=0)
    a=p.parse_args()
    if min(a.games,a.validation_games,a.epochs,a.batches)<1 or max(a.games,a.validation_games)>=100000 or a.seed_offset<0 or len(set(a.seeds))!=len(a.seeds):p.error('Invalid budgets/seeds')
    a.out.mkdir(parents=True,exist_ok=True);torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    identity=dict(games=a.games,validation_games=a.validation_games,epochs=a.epochs,batches=a.batches,
                  seeds=a.seeds,seed_offset=a.seed_offset,sources=source_hashes())
    manifest=a.out/'manifest.json'
    if manifest.exists() and json.loads(manifest.read_text())!=identity:raise ValueError('Pretraining configuration/source mismatch')
    atomic_json(manifest,identity)
    train=generate(a.games,101000000+a.seed_offset,a.out/'train.pt')
    val=generate(a.validation_games,101100000+a.seed_offset,a.out/'validation.pt')
    phase_ids=[np.where(train['phases'].numpy()==v)[0] for v in sorted(set(train['phases'].tolist()))]
    started=time.perf_counter()
    for seed in a.seeds:
        out=a.out/f'seed{seed}';out.mkdir(exist_ok=True)
        if (out/'complete.json').exists():continue
        torch.manual_seed(seed);rng=np.random.default_rng(seed)
        actor=Actor(128,3);optimizer=torch.optim.Adam(actor.parameters(),lr=1e-3)
        epoch0=0;best=-1.;history=[]
        if (out/'latest.pt').exists():
            saved=torch.load(out/'latest.pt',weights_only=True)
            actor.load_state_dict(saved['actor']);optimizer.load_state_dict(saved['optimizer'])
            rng.bit_generator.state=saved['numpy_rng'];torch.set_rng_state(saved['torch_rng'])
            epoch0=saved['epoch'];best=saved['best'];history=saved['history']
        for epoch in range(epoch0,a.epochs):
            actor.train();losses=[]
            for _ in range(a.batches):
                ids=np.array([rng.choice(phase_ids[int(k)]) for k in rng.integers(len(phase_ids),size=128)])
                o,aa=batch(train,ids);d=distribution(actor,o,aa);loss=-d.log_prob(train['labels'][ids]).mean()
                if not torch.isfinite(loss):raise FloatingPointError('Nonfinite imitation loss')
                optimizer.zero_grad(set_to_none=True);loss.backward()
                torch.nn.utils.clip_grad_norm_(actor.parameters(),1.,error_if_nonfinite=True);optimizer.step()
                losses.append(float(loss.detach()))
            actor.eval();metrics=accuracy(actor,val)
            payload=dict(feature_version=3,ruleset='v0.3',hidden=128,seed=seed,actor=actor.state_dict(),epoch=epoch+1,
                         algorithm='fixed-rule imitation initialization',validation=metrics)
            if metrics['macro_phase_accuracy']>best:
                best=metrics['macro_phase_accuracy'];atomic_torch(out/'actor_best.pt',payload)
            history.append(dict(epoch=epoch+1,loss=float(np.mean(losses)),**metrics))
            atomic_torch(out/'latest.pt',dict(**payload,optimizer=optimizer.state_dict(),numpy_rng=rng.bit_generator.state,
                torch_rng=torch.get_rng_state(),best=best,history=history))
            atomic_json(out/'metrics.json',history)
            atomic_json(a.out/'status.json',dict(status='running',seed=seed,epoch=epoch+1,target_epochs=a.epochs,
                        validation=metrics,elapsed_seconds=time.perf_counter()-started))
            print(f'BC seed={seed} epoch={epoch+1} accuracy={metrics["accuracy"]:.3f} macro={metrics["macro_phase_accuracy"]:.3f}',flush=True)
        atomic_json(out/'complete.json',dict(seed=seed,epochs=a.epochs,best_macro=best))
    atomic_json(a.out/'status.json',dict(status='complete',seeds=a.seeds,elapsed_seconds=time.perf_counter()-started))


if __name__=='__main__':main()
