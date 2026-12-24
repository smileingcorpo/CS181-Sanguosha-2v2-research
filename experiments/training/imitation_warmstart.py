"""Observation-only imitation initialization for the separately labelled MAPPO variant.

Demonstrations and held-out validation use disjoint entire games, not a random
split of correlated decision rows. All labels come from the unchanged rule bot.
"""
from collections import Counter
from pathlib import Path
import argparse,json,random,time,hashlib
import numpy as np
import torch
from sgs2v2.engine import Game
from sgs2v2.agents.probability.agent import HeuristicAgent,AgentParams
from sgs2v2.agents.baselines import FixedRuleAgent,RandomAgent
from sgs2v2.agents.mappo.features import codec_for_version
from sgs2v2.agents.mappo.networks import Actor,distribution
from experiments.training.train_mappo import atomic_json,atomic_torch


PHASES=codec_for_version(2).PHASES


def generate(games,seed_start,path):
    if path.exists():
        saved=torch.load(path,weights_only=True)
        if saved['games']!=games or saved['seed_start']!=seed_start:raise ValueError('Demonstration configuration mismatch')
        return saved
    codec=codec_for_version(2);teacher=HeuristicAgent();fixed=FixedRuleAgent()
    obs_rows=[];action_rows=[];labels=[];phases=[];sizes=[];counts=Counter()
    for index in range(games):
        game=Game(seed_start+index,ruleset='v0.2');rival=[teacher,fixed,RandomAgent(seed_start+index)][index%3]
        steps=0
        while not game.terminal:
            obs=game.observe(game.current);legal=obs['legal_actions']
            if len(legal)>1:
                label=teacher.choose_action(obs);obs_rows.append(codec.encode_observation(obs));a=codec.encode_actions(obs)
                action_rows.append(a);sizes.append(len(a));labels.append(legal.index(label));phases.append(PHASES.index(obs['phase']));counts[obs['phase']]+=1
            bot=teacher if game.players[game.current]['team']==index%2 else rival
            game.step(bot.choose_action(obs));steps+=1
            if steps>10000:raise RuntimeError('Demonstration safety cap')
            if any(p['hand'] is not None for p in obs['players'] if p['seat']!=obs['viewer']):raise AssertionError('Private label boundary')
        if (index+1)%100==0:print(f'demonstrations games={index+1}/{games} choice_rows={len(labels)}',flush=True)
    payload=dict(observations=torch.from_numpy(np.stack(obs_rows)),actions=torch.from_numpy(np.concatenate(action_rows)),
        offsets=torch.tensor(np.cumsum([0]+sizes),dtype=torch.int64),labels=torch.tensor(labels,dtype=torch.int64),
        phases=torch.tensor(phases,dtype=torch.int64),games=games,seed_start=seed_start,phase_counts=dict(counts))
    atomic_torch(path,payload);return payload


def batch(data,ids):
    offsets=data['offsets'];return data['observations'][ids].numpy(),[data['actions'][int(offsets[i]):int(offsets[i+1])].numpy() for i in ids]


@torch.no_grad()
def accuracy(actor,data):
    total=Counter();correct=Counter();loss=0.
    for start in range(0,len(data['labels']),256):
        ids=np.arange(start,min(start+256,len(data['labels'])));o,a=batch(data,ids);d=distribution(actor,o,a)
        picked=d.logits.argmax(-1);truth=data['labels'][ids];loss+=float(-d.log_prob(truth).sum())
        for phase,right in zip(data['phases'][ids].tolist(),(picked==truth).tolist()):total[phase]+=1;correct[phase]+=right
    per={PHASES[p]:correct[p]/n for p,n in total.items()}
    return dict(accuracy=sum(correct.values())/sum(total.values()),macro_phase_accuracy=float(np.mean(list(per.values()))),
                phase_accuracy=per,cross_entropy=loss/sum(total.values()))


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--games',type=int,default=1200);p.add_argument('--validation-games',type=int,default=150)
    p.add_argument('--epochs',type=int,default=20);p.add_argument('--seeds',nargs='+',type=int,default=[11,22,33])
    p.add_argument('--hidden',type=int,default=128);a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    if min(a.games,a.validation_games,a.epochs,a.hidden)<=0 or a.games>=100000 or len(set(a.seeds))!=len(a.seeds):p.error('Invalid demonstration budgets or seeds')
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True);started=time.perf_counter()
    train=generate(a.games,76100000,a.out/'training_demonstrations.pt')
    val=generate(a.validation_games,76200000,a.out/'validation_demonstrations.pt')
    if a.games>=100000:raise ValueError('Demonstration seed ranges overlap')
    atomic_json(a.out/'dataset_manifest.json',dict(training_games=a.games,validation_games=a.validation_games,
       train_seed_start=76100000,validation_seed_start=76200000,training_choice_rows=len(train['labels']),validation_choice_rows=len(val['labels']),
       training_phases=train['phase_counts'],validation_phases=val['phase_counts'],label_source='unchanged observation-only HeuristicAgent',
       sampling='uniform observed phase, then uniform row in that phase; held-out complete games'))
    phase_ids={int(k):np.where(train['phases'].numpy()==k)[0] for k in torch.unique(train['phases']).tolist()}
    for seed in a.seeds:
        out=a.out/f'seed{seed}';out.mkdir(exist_ok=True)
        if (out/'complete.json').exists():continue
        torch.manual_seed(seed);rng=np.random.default_rng(seed);actor=Actor(a.hidden,2);optim=torch.optim.Adam(actor.parameters(),lr=1e-3)
        best=-1.;history=[];start_epoch=0;n=len(train['labels'])
        if (out/'latest.pt').exists():
            saved=torch.load(out/'latest.pt',weights_only=True)
            actor.load_state_dict(saved['actor']);optim.load_state_dict(saved['optimizer'])
            rng.bit_generator.state=saved['numpy_rng'];torch.set_rng_state(saved['torch_rng']);start_epoch=saved['epoch']
            history=json.loads((out/'metrics.json').read_text()) if (out/'metrics.json').exists() else []
            if (out/'actor_best.pt').exists():best=torch.load(out/'actor_best.pt',weights_only=True)['validation_metrics']['macro_phase_accuracy']
        for epoch in range(start_epoch,a.epochs):
            losses=[];actor.train()
            for _ in range((n+255)//256):
                keys=rng.choice(list(phase_ids),size=256)
                ids=np.array([rng.choice(phase_ids[int(k)]) for k in keys]);o,aa=batch(train,ids)
                d=distribution(actor,o,aa);loss=-d.log_prob(train['labels'][ids]).mean()
                optim.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(actor.parameters(),1.,error_if_nonfinite=True);optim.step();losses.append(float(loss.detach()))
            actor.eval();metrics=accuracy(actor,val);row=dict(epoch=epoch+1,training_loss=float(np.mean(losses)),**metrics);history.append(row)
            payload=dict(feature_version=2,ruleset='v0.2',hidden=a.hidden,seed=seed,actor=actor.state_dict(),epoch=epoch+1,
                         algorithm='phase-balanced rule imitation initialization',validation_metrics=metrics)
            atomic_torch(out/'latest.pt',dict(**payload,optimizer=optim.state_dict(),numpy_rng=rng.bit_generator.state,torch_rng=torch.get_rng_state()))
            if metrics['macro_phase_accuracy']>best:
                best=metrics['macro_phase_accuracy'];atomic_torch(out/'actor_best.pt',payload)
            atomic_json(out/'metrics.json',history)
            atomic_json(a.out/'status.json',dict(status='pretraining',seed=seed,epoch=epoch+1,epochs=a.epochs,validation=metrics,elapsed_seconds=time.perf_counter()-started))
            print(f'pretrain seed={seed} epoch={epoch+1} accuracy={metrics["accuracy"]:.3f} phase_macro={metrics["macro_phase_accuracy"]:.3f}',flush=True)
        atomic_json(out/'complete.json',dict(best_macro_phase_accuracy=best,epochs=a.epochs,seed=seed))
    atomic_json(a.out/'status.json',dict(status='complete',elapsed_seconds=time.perf_counter()-started,seeds=a.seeds))


if __name__=='__main__':main()