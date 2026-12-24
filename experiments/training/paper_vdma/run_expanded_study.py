"""Queued, frozen v0.2 paper-method ablations with common blind evaluations.

Four variants isolate n-step returns, monotonic value mixing, and potential
shaping. This is an explicit adaptation, never an exact author reproduction.
"""
from __future__ import annotations
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
import argparse, hashlib, json, os, shutil, subprocess, sys, threading, time
import numpy as np
from experiments.training.train_mappo import atomic_json
from experiments.training.paper_vdma.train import source_hashes

VARIANTS = {
    'vdma_td1': ('vdma_core', 1, 'terminal'),
    'vdma_td8': ('vdma_core', 8, 'terminal'),
    'ac_td8': ('recurrent_ac', 8, 'terminal'),
    'ac_td8_potential': ('recurrent_ac', 8, 'potential'),
}
OPPONENTS = ('balanced', 'fixed', 'aggressive', 'random')

def read(path, default=None):
    return json.loads(Path(path).read_text(encoding='utf-8')) if Path(path).exists() else default

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def live_pid(pid):
    if not pid: return False
    if os.name == 'nt':
        import ctypes
        handle = ctypes.windll.kernel32.OpenProcess(0x1000, False, int(pid))
        if handle:
            ctypes.windll.kernel32.CloseHandle(handle)
            return True
        code = ctypes.windll.kernel32.GetLastError()
        if code == 5: raise PermissionError('Cannot verify lock owner; refusing duplicate work')
        return False
    try: os.kill(int(pid), 0); return True
    except ProcessLookupError: return False

def command(out, variant, seed, args):
    mode, n, reward = VARIANTS[variant]
    return [sys.executable, '-B', '-u', '-m', 'experiments.training.paper_vdma.train',
        '--out',str(out),'--ruleset','v0.2','--mode',mode,'--seed',str(seed),
        '--steps',str(args.steps),'--return-steps',str(n),'--reward-mode',reward,
        '--n-envs',str(args.n_envs),'--horizon',str(args.horizon),
        '--hidden',str(args.hidden),'--mix-hidden',str(args.mix_hidden),
        '--eval-every',str(args.eval_every),'--eval-pairs',str(args.validation_pairs),
        '--validation-seed',str(args.validation_seed),'--validation-opponents',
        'balanced','fixed','aggressive','--save-best-validation','--archive-full']

def model_agent(path):
    import torch
    from sgs2v2.agents.mappo.agent import MAPPOAgent
    from sgs2v2.agents.paper_vdma.agent import PaperVDMAAgent
    payload = torch.load(path, map_location='cpu', weights_only=True)
    return PaperVDMAAgent(path) if 'paper_version' in payload else MAPPOAgent(path)

def evaluate_checkpoint(path, opponent, pairs, seed, rival_path=None):
    """Paired deals; distinct recurrent memories per seat, reset each game."""
    import torch
    from dataclasses import replace
    from sgs2v2.engine import Game
    from sgs2v2.agents.probability.agent import AgentParams, HeuristicAgent
    from sgs2v2.agents.baselines.fixed import FixedRuleAgent
    torch.set_num_threads(1)
    candidates = {s:model_agent(path) for s in range(4)}
    rivals = {s:model_agent(rival_path) for s in range(4)} if rival_path else None
    rule = FixedRuleAgent() if opponent == 'fixed' else HeuristicAgent(replace(AgentParams(),kill_damage=2.6,low_hp_bonus=3.4)) if opponent == 'aggressive' else HeuristicAgent()
    rows = []; started = time.perf_counter()
    with torch.no_grad():
        for i in range(pairs):
            for team in (0,1):
                for agent in [*candidates.values(), *(rivals.values() if rivals else [])]:
                    if hasattr(agent, 'reset'): agent.reset()
                game = Game(seed+i, ruleset='v0.2'); decisions = 0; own = 0; seconds = 0.
                while not game.terminal:
                    seat = game.current; obs = game.observe(seat)
                    if game.players[seat]['team'] == team:
                        tick = time.perf_counter(); action = candidates[seat].choose_action(obs)
                        seconds += time.perf_counter()-tick; own += 1
                    elif rivals: action = rivals[seat].choose_action(obs)
                    elif opponent == 'random': action = game.policy_rng.choice(obs['legal_actions'])
                    else: action = rule.choose_action(obs)
                    game.step(action); decisions += 1
                    if decisions > 10000: raise RuntimeError('Safety cap; not counted as draw')
                rows.append(dict(seed=seed+i,candidate_team=team,win=int(game.winner==team),
                    draw=int(game.winner is None),turns=game.turn_count,decisions=decisions,
                    candidate_decisions=own,candidate_seconds=seconds))
    return dict(games=len(rows),wins=sum(r['win'] for r in rows),draws=sum(r['draw'] for r in rows),
        win_rate=float(np.mean([r['win'] for r in rows])),rows=rows,
        elapsed_seconds=time.perf_counter()-started,model_sha256=sha(path),
        opponent=opponent,rival_sha256=sha(rival_path) if rival_path else None)

def paired_delta(candidate, reference, repetitions=4000):
    """Resample trained-seed and common-deal blocks, retaining swapped seats."""
    matrices = []
    for ca, re in zip(candidate, reference):
        aa = {(r['seed'],r['candidate_team']):r['win'] for r in ca['rows']}
        bb = {(r['seed'],r['candidate_team']):r['win'] for r in re['rows']}
        if aa.keys() != bb.keys(): raise ValueError('Unmatched test deals')
        deals = sorted({k[0] for k in aa})
        matrices.append([np.mean([aa[d,t]-bb[d,t] for t in (0,1)]) for d in deals])
    data = np.asarray(matrices); rng = np.random.default_rng(77139)
    samples = [data[rng.integers(len(data),size=len(data))][:,rng.integers(data.shape[1],size=data.shape[1])].mean() for _ in range(repetitions)]
    return dict(delta=float(data.mean()),ci95=np.quantile(samples,[.025,.975]).tolist(),
        trained_seeds=len(data),paired_deals_per_seed=data.shape[1],
        limitation='Only three trained seeds; interval is not proof of algorithm-wide superiority.')

def report(root, models, seeds, variants):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    rates = {}; differences = []
    for selection in ('final','selected'):
        for variant in variants:
            key = variant+'_'+selection
            rates[key] = {o:float(np.mean([read(root/'evaluation'/f'{key}_seed{s}_{o}.json')['win_rate'] for s in seeds])) for o in OPPONENTS}
            for opponent in OPPONENTS:
                ca = [read(root/'evaluation'/f'{key}_seed{s}_{opponent}.json') for s in seeds]
                re = [read(root/'evaluation'/f'original_final_seed{s}_{opponent}.json') for s in seeds]
                differences.append(dict(method=key,reference='original_final',opponent=opponent,**paired_delta(ca,re)))
    for label in sorted({m['label'] for m in models if m['kind']=='reference'}):
        rates[label] = {o:float(np.mean([read(root/'evaluation'/f'{label}_seed{s}_{o}.json')['win_rate'] for s in seeds])) for o in OPPONENTS}
    ablations = []
    for a,b in (('vdma_td8','vdma_td1'),('vdma_td8','ac_td8'),('ac_td8_potential','ac_td8')):
        if a not in variants or b not in variants: continue
        for o in OPPONENTS:
            ca = [read(root/'evaluation'/f'{a}_final_seed{s}_{o}.json') for s in seeds]
            re = [read(root/'evaluation'/f'{b}_final_seed{s}_{o}.json') for s in seeds]
            ablations.append(dict(candidate=a,reference=b,opponent=o,**paired_delta(ca,re)))
    atomic_json(root/'comparison.json',dict(win_rates=rates,vs_original=differences,ablations=ablations,
        primary='Final checkpoint vs balanced; selected checkpoint secondary; no test selection',
        caveat='Adapted rules, no classifier reward; direct MAPPO comparisons change multiple components.'))
    fig,axes = plt.subplots(1,3,figsize=(12,3.6),sharey=True)
    labels = {'vdma_td1':'VDMA 1-step','vdma_td8':'VDMA 8-step','ac_td8':'AC 8-step','ac_td8_potential':'AC 8-step + shaping'}
    for ax,o in zip(axes,OPPONENTS[:3]):
        for v in variants:
            y=[read(root/'evaluation'/f'{v}_{sel}_seed{s}_{o}.json')['win_rate'] for sel in ('final','selected') for s in seeds]
            ax.plot([0,1],[np.mean(y[:len(seeds)]),np.mean(y[len(seeds):])],marker='o',label=labels[v])
        ax.axhline(rates['original_final'][o],color='black',ls='--',lw=1,label='Original MAPPO')
        ax.set_title(o.capitalize());ax.set_xticks([0,1],['Final','Validation-selected']);ax.set_ylim(0,1);ax.grid(alpha=.2)
    axes[0].set_ylabel('Win rate');axes[-1].legend(fontsize=8,loc='best');fig.tight_layout()
    for ext in ('png','pdf'): fig.savefig(root/f'test_comparison.{ext}',dpi=220)
    plt.close(fig)
    fig,ax=plt.subplots(figsize=(6.5,4))
    for v in variants:
        tables=[]
        for s in seeds:
            rows=[json.loads(l) for l in (root/'training'/f'{v}_seed{s}'/'evaluations.jsonl').read_text(encoding='utf-8').splitlines() if l]
            tables.append({r['steps']:r['score'] for r in rows})
        xs=sorted(set.intersection(*(set(t) for t in tables)));ys=np.array([[t[x] for x in xs] for t in tables])
        ax.plot(np.array(xs)/1e6,ys.mean(0),label=labels[v]);ax.fill_between(np.array(xs)/1e6,ys.min(0),ys.max(0),alpha=.12)
    ax.set(xlabel='Allied decisions (million)',ylabel='Validation portfolio win rate',ylim=(0,1));ax.grid(alpha=.2);ax.legend(fontsize=8);fig.tight_layout()
    for ext in ('png','pdf'):fig.savefig(root/f'learning_curve.{ext}',dpi=220)
    plt.close(fig)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,required=True);p.add_argument('--upstream',type=Path,required=True)
    p.add_argument('--steps',type=int,default=2000000);p.add_argument('--seeds',type=int,nargs='+',default=[11,22,33])
    p.add_argument('--variants',nargs='+',choices=VARIANTS,default=list(VARIANTS))
    p.add_argument('--workers',type=int,default=3);p.add_argument('--n-envs',type=int,default=8)
    p.add_argument('--horizon',type=int,default=32);p.add_argument('--hidden',type=int,default=64);p.add_argument('--mix-hidden',type=int,default=32)
    p.add_argument('--eval-every',type=int,default=100000);p.add_argument('--validation-pairs',type=int,default=30)
    p.add_argument('--test-pairs',type=int,default=200);p.add_argument('--direct-pairs',type=int,default=100)
    p.add_argument('--validation-seed',type=int,default=109000000);p.add_argument('--test-seed',type=int,default=110000000)
    p.add_argument('--pilot',action='store_true',help='Bypass predecessor gate; only completed original references')
    a=p.parse_args();a.out=a.out.resolve();a.upstream=a.upstream.resolve()
    if min(a.steps,a.workers,a.test_pairs,a.validation_pairs,a.eval_every,a.n_envs,a.horizon) < 1:p.error('Positive budgets required')
    if len(set(a.seeds))!=len(a.seeds):p.error('Duplicate seeds')
    a.out.mkdir(parents=True,exist_ok=True)
    for folder in ('training','logs','job_results','evaluation','references','direct'):(a.out/folder).mkdir(exist_ok=True)
    root=Path(__file__).resolve().parents[3];hashes=source_hashes()
    config={k:str(v) if isinstance(v,Path) else v for k,v in vars(a).items()}
    old=read(a.out/'study_config.json')
    if old is not None and old != config:raise ValueError('Cannot alter frozen study configuration')
    atomic_json(a.out/'study_config.json',config)
    import msvcrt
    lock=(a.out/'controller.lock').open('a+b');lock.seek(0);lock.write(b'1');lock.flush();lock.seek(0)
    msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
    processes={};results={};mutex=threading.Lock();start=time.perf_counter()
    def save(state,error=None):
        tasks={f'{v}_seed{s}':read(a.out/'training'/f'{v}_seed{s}'/'status.json',{'status':'queued','steps':0}) for s in a.seeds for v in a.variants}
        with mutex:active=dict(processes)
        payload=dict(status=state,pid=os.getpid(),updated=datetime.now().astimezone().isoformat(),elapsed_seconds=time.perf_counter()-start,
            predecessor=str(a.upstream),training=tasks,active=active,completed_evaluation_files=len(list((a.out/'evaluation').glob('*.json'))),error=error)
        atomic_json(a.out/'status.json',payload)
        lines=['# Expanded paper-method study','',f'Status: {state}','','| Run | State | Decisions |','|---|---|---:|']
        lines += [f"| {name} | {t['status']} | {t.get('steps',0)}/{a.steps} |" for name,t in tasks.items()]
        (a.out/'STATUS.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    def train(v,s):
        name=f'{v}_seed{s}';out=a.out/'training'/name
        if read(out/'status.json',{}).get('status')=='complete':
            if read(out/'status.json')['steps'] < a.steps:raise ValueError('Premature completion')
            return
        cmd=command(out,v,s,a)
        if (out/'training.lock').exists():
            owner=int((out/'training.lock').read_text())
            if live_pid(owner):raise RuntimeError(f'Existing training process {owner} still alive')
            (out/'training.lock').unlink()
        if (out/'latest.pt').exists():cmd+=['--resume']
        with (a.out/'logs'/f'{name}.log').open('a',encoding='utf-8') as log:
            child=subprocess.Popen(cmd,cwd=root,stdout=log,stderr=subprocess.STDOUT,creationflags=subprocess.CREATE_NO_WINDOW if os.name=='nt' else 0,
                env=dict(os.environ,PYTHONUTF8='1',PYTHONUNBUFFERED='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1'))
            with mutex:processes[name]=dict(pid=child.pid,command=cmd)
            code=child.wait()
        state=read(out/'status.json',{});ok=code==0 and state.get('status')=='complete' and state.get('steps',0)>=a.steps
        atomic_json(a.out/'job_results'/f'{name}.json',dict(returncode=code,status='complete' if ok else 'failed',child_state=state))
        with mutex:processes.pop(name,None)
        if not ok:raise RuntimeError(f'{name} failed with exit code {code}')
    try:
        if not a.pilot:
            while True:
                status=read(a.upstream/'status.json',{})
                if status.get('status')=='complete':
                    if not read(a.upstream/'audit.json',{}).get('passed'):raise RuntimeError('Predecessor lacks passing audit')
                    break
                if status.get('status') in ('failed','interrupted'):raise RuntimeError('Predecessor failed; no automatic overlap')
                save('waiting_for_mappo_improvement');time.sleep(15)
            atomic_json(a.out/'predecessor_audit.json',read(a.upstream/'audit.json'))
        models=[]
        for s in a.seeds:
            source=a.upstream/'baseline_models'/f'centralized_seed{s}'/'actor_latest.pt'
            references=[('original_final',source)]
            if not a.pilot:
                references += [(v+'_final',a.upstream/'training'/f'{v}_seed{s}'/'actor_latest.pt') for v in ('warmstart','anchored')]
            for label,src in references:
                dest=a.out/'references'/f'{label}_seed{s}.pt'
                if not src.exists():raise FileNotFoundError(src)
                if dest.exists() and sha(dest)!=sha(src):raise ValueError('Reference changed')
                if not dest.exists():shutil.copy2(src,dest)
                models.append(dict(label=label,seed=s,path=str(dest),kind='reference'))
        atomic_json(a.out/'reference_manifest.json',{m['path']:sha(m['path']) for m in models})
        with ThreadPoolExecutor(max_workers=a.workers) as pool:
            futures=[pool.submit(train,v,s) for s in a.seeds for v in a.variants]
            while not all(f.done() for f in futures):save('training');time.sleep(15)
            for f in futures:f.result()
        for s in a.seeds:
            for v in a.variants:
                out=a.out/'training'/f'{v}_seed{s}'
                for sel,file in [('final','actor_latest.pt'),('selected','actor_best.pt')]:
                    models.append(dict(label=v+'_'+sel,seed=s,path=str(out/file),kind='paper'))
        frozen_models={m['path']:sha(m['path']) for m in models};atomic_json(a.out/'model_manifest.json',frozen_models)
        def test(m,o):
            dest=a.out/'evaluation'/f"{m['label']}_seed{m['seed']}_{o}.json"
            if dest.exists():
                existing=read(dest)
                if existing['model_sha256']!=sha(m['path']) or existing['games']!=2*a.test_pairs:raise ValueError('Evaluation cache mismatch')
                return
            result=evaluate_checkpoint(m['path'],o,a.test_pairs,a.test_seed)
            result.update(method=m['label'],training_seed=m['seed'],split='blind_test')
            atomic_json(dest,result)
        with ThreadPoolExecutor(max_workers=a.workers) as pool:
            futures=[pool.submit(test,m,o) for m in models for o in OPPONENTS]
            while not all(f.done() for f in futures):save('evaluating');time.sleep(15)
            for f in futures:f.result()
        if a.direct_pairs:
            lookup={(m['label'],m['seed']):m['path'] for m in models}
            jobs=[('vdma_td8_final','original_final'),('ac_td8_potential_final','original_final'),('vdma_td8_final','ac_td8_final')]
            def direct(aa,bb,s):
                dest=a.out/'direct'/f'{aa}_vs_{bb}_seed{s}.json'
                if dest.exists():return
                atomic_json(dest,evaluate_checkpoint(lookup[aa,s],bb,a.direct_pairs,a.test_seed+1000000,lookup[bb,s]))
            with ThreadPoolExecutor(max_workers=a.workers) as pool:
                futures=[pool.submit(direct,aa,bb,s) for aa,bb in jobs for s in a.seeds if (aa,s) in lookup and (bb,s) in lookup]
                while not all(f.done() for f in futures):save('direct_matches');time.sleep(15)
                for f in futures:f.result()
        report(a.out,models,a.seeds,a.variants)
        expected=len(models)*len(OPPONENTS)
        files=list((a.out/'evaluation').glob('*.json'))
        if len(files)!=expected:raise RuntimeError('Incomplete test grid')
        for path in files:
            value=read(path);keys={(r['seed'],r['candidate_team']) for r in value['rows']}
            expected_keys={(a.test_seed+i,t) for i in range(a.test_pairs) for t in (0,1)}
            if keys!=expected_keys or len(value['rows'])!=len(keys):raise RuntimeError('Missing/duplicate test rows')
        if hashes!=source_hashes():raise RuntimeError('Frozen sources changed')
        if frozen_models!={path:sha(path) for path in frozen_models}:raise RuntimeError('Frozen models changed')
        atomic_json(a.out/'audit.json',dict(passed=True,training_runs=len(a.seeds)*len(a.variants),models=len(models),
            test_games=expected*2*a.test_pairs,direct_games=sum(read(f)['games'] for f in (a.out/'direct').glob('*.json')),
            source_sha256=hashes,common_deals=True,validation_only_selection=True,classification='paper adaptations, not exact reproduction'))
        save('complete')
    except BaseException as exc:save('failed',repr(exc));raise
    finally:lock.seek(0);msvcrt.locking(lock.fileno(),msvcrt.LK_UNLCK,1);lock.close()

if __name__=='__main__':main()
