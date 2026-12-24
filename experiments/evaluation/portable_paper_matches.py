"""Offline export/run/merge for frozen paper-study evaluation cells.

No network service, shared writable directory, absolute worker model paths,
training synchronization, or changes to an already-running frozen controller.
Each job includes both sides of every deal; whole-cell results are resumable.
"""
from __future__ import annotations
import argparse,hashlib,importlib.metadata,json,os,platform,shutil,sys,time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

OPPONENTS=('balanced','fixed','aggressive','random')

def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))
def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def canonical(obj):return json.dumps(obj,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
def atomic(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+'.tmp');tmp.write_text(json.dumps(value,indent=2,allow_nan=False),encoding='utf-8');tmp.replace(path)

def identity(manifest):return hashlib.sha256(canonical({k:v for k,v in manifest.items() if k!='bundle_id'})).hexdigest()
def assigned(jobs,part,parts):
    if parts<1 or not 0<=part<parts:raise ValueError('Use zero-based part in [0, parts)')
    return [job for i,job in enumerate(jobs) if i%parts==part]

def verify(bundle):
    m=read(bundle/'manifest.json')
    if identity(m)!=m['bundle_id']:raise ValueError('Manifest content changed')
    for relative,expected in {**m['source_sha256'],**{x['path']:x['sha256'] for x in m['models']}}.items():
        path=(bundle/relative).resolve()
        if not path.is_relative_to(bundle.resolve()):raise ValueError('Path leaves bundle')
        if digest(path)!=expected:raise ValueError('Source/model checksum mismatch: '+relative)
    return m

def export(study,out,reference_only=False,pairs=None):
    study=study.resolve();out=out.resolve()
    if out.exists():raise ValueError('Refusing to overwrite an existing bundle')
    freeze=read(study/'freeze_manifest.json');config=read(study/'study_config.json')
    wanted=config['test_pairs'] if pairs is None else pairs
    if wanted<1:raise ValueError('Positive pair count required')
    selections=[]
    for seed in config['seeds']:
        reference=study/'references'/f'original_final_seed{seed}.pt'
        if not reference.exists():reference=Path(config['upstream'])/'baseline_models'/f'centralized_seed{seed}'/'actor_latest.pt'
        selections.append(('original_final',seed,reference))
    if not reference_only:
        if not (study/'model_manifest.json').exists():raise ValueError('Wait for frozen models, or export --reference-only now')
        frozen_models=read(study/'model_manifest.json')
        selections=[]
        for seed in config['seeds']:
            for label in ('original_final','warmstart_final','anchored_final'):
                selections.append((label,seed,study/'references'/f'{label}_seed{seed}.pt'))
            for variant in config['variants']:
                for selection,file in [('final','actor_latest.pt'),('selected','actor_best.pt')]:
                    selections.append((variant+'_'+selection,seed,study/'training'/f'{variant}_seed{seed}'/file))
        for _,_,path in selections:
            if frozen_models.get(str(path))!=digest(path):raise ValueError('Frozen model manifest mismatch')
    for _,_,path in selections:
        if not path.exists():raise FileNotFoundError(path)
    out.mkdir(parents=True);models=[];hashes={}
    for relative,expected in freeze['source_sha256'].items():
        src=study/'source_snapshot'/relative
        if digest(src)!=expected:raise ValueError('Study snapshot checksum mismatch')
        dst=out/relative;dst.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(src,dst);hashes[relative]=expected
    for label,seed,path in selections:
        relative=f'models/{label}_seed{seed}.pt';dst=out/relative;dst.parent.mkdir(exist_ok=True);shutil.copy2(path,dst)
        models.append(dict(id=f'{label}_seed{seed}',label=label,seed=seed,path=relative,sha256=digest(dst)))
    # The portable driver is separate from the original immutable study sources.
    driver=out/'run_matches.py';shutil.copy2(Path(__file__),driver);hashes['run_matches.py']=digest(driver)
    jobs=[]
    for model in models:
        for opponent in OPPONENTS:
            filename=f"{model['id']}_{opponent}.json"
            if wanted==config['test_pairs'] and (study/'evaluation'/filename).exists():continue
            jobs.append(dict(id=filename[:-5],model=model['id'],opponent=opponent,
                pairs=wanted,seed=config['test_seed'],folder='evaluation',filename=filename,rival=None))
    if not reference_only:
        available={m['id'] for m in models}
        for aa,bb in [('vdma_td8_final','original_final'),('ac_td8_potential_final','original_final'),('vdma_td8_final','ac_td8_final')]:
            for seed in config['seeds']:
                first=f'{aa}_seed{seed}';second=f'{bb}_seed{seed}'
                if first not in available or second not in available:continue
                filename=f'{aa}_vs_{bb}_seed{seed}.json'
                if (study/'direct'/filename).exists():continue
                jobs.append(dict(id=filename[:-5],model=first,rival=second,opponent=bb,
                    pairs=config['direct_pairs'],seed=config['test_seed']+1000000,folder='direct',filename=filename))
    manifest=dict(version=1,study_freeze_sha256=digest(study/'freeze_manifest.json'),
        source_sha256=hashes,models=models,jobs=jobs,test_pairs=wanted,test_seed=config['test_seed'],
        official_test_pairs=config['test_pairs'],pilot_override=wanted!=config['test_pairs'])
    manifest['bundle_id']=identity(manifest);atomic(out/'manifest.json',manifest)
    requirements=[]
    for name in ('numpy','torch','matplotlib'):
        requirements.append(name+'=='+importlib.metadata.version(name).split('+')[0])
    (out/'requirements.txt').write_text('\n'.join(requirements)+'\n',encoding='utf-8')
    (out/'README.txt').write_text("""Frozen offline match bundle. Python 3.10+; CPU execution.
Install the requirements in a local environment. No original project path needed.
For three devices, use a DIFFERENT part number on each device:
  python -B run_matches.py run --part 0 --parts 3 --workers 2
  python -B run_matches.py run --part 1 --parts 3 --workers 2
  python -B run_matches.py run --part 2 --parts 3 --workers 2
Use the SAME --parts value on every device. Part numbers start at zero.
Rerun the same command after interruption: completed cells are verified/skipped.
Each device writes its OWN results/part_N directory. Return that directory.
A cell contains both swapped teams for every seed. Never average percentages.
Keep software versions consistent. Hardware timing is reported per worker.
Changing --parts later may duplicate computation; merge still checks/deduplicates.
""",encoding='utf-8')
    archive=shutil.make_archive(str(out),'zip',root_dir=out)
    return dict(bundle=str(out),archive=archive,jobs=len(jobs),games=sum(2*j['pairs'] for j in jobs),bundle_id=manifest['bundle_id'])

def validate_result(manifest,job,envelope):
    if envelope.get('bundle_id')!=manifest['bundle_id'] or envelope.get('job_id')!=job['id']:raise ValueError('Wrong experiment/task')
    value=envelope['result'];lookup={m['id']:m for m in manifest['models']}
    if value['model_sha256']!=lookup[job['model']]['sha256']:raise ValueError('Wrong candidate weights')
    rival=lookup[job['rival']]['sha256'] if job.get('rival') else None
    if value.get('rival_sha256')!=rival or value['opponent']!=job['opponent']:raise ValueError('Wrong opponent')
    rows=value['rows'];keys=[(r['seed'],r['candidate_team']) for r in rows]
    expected={(job['seed']+i,t) for i in range(job['pairs']) for t in (0,1)}
    if set(keys)!=expected or len(keys)!=len(expected):raise ValueError('Duplicate/missing/swapped deal')
    if value['games']!=len(rows) or value['wins']!=sum(r['win'] for r in rows) or value['draws']!=sum(r['draw'] for r in rows):raise ValueError('Invalid totals')
    if any(r['win'] not in (0,1) or r['draw'] not in (0,1) or r['win']+r['draw']>1 for r in rows):raise ValueError('Invalid outcomes')
    if abs(value['win_rate']-value['wins']/len(rows))>1e-12:raise ValueError('Invalid win rate')
    return value

def outcomes(value):
    return sorted((r['seed'],r['candidate_team'],r['win'],r['draw'],r['turns'],r['decisions'],r['candidate_decisions']) for r in value['rows'])

def run(bundle,part,parts,workers=1,limit=0):
    bundle=bundle.resolve()
    if Path(__file__).resolve() != (bundle/'run_matches.py').resolve():
        # A fresh interpreter guarantees imports use the frozen bundle, even
        # when the caller invoked this tool through a different project root.
        import subprocess
        cmd=[sys.executable,'-B',str(bundle/'run_matches.py'),'run','--bundle',str(bundle),'--part',str(part),'--parts',str(parts),'--workers',str(workers),'--limit',str(limit)]
        subprocess.run(cmd,cwd=bundle,check=True,creationflags=subprocess.CREATE_NO_WINDOW if os.name=='nt' else 0)
        return read(bundle/'results'/f'part_{part}'/'worker_status.json')
    manifest=verify(bundle);jobs=assigned(manifest['jobs'],part,parts)
    if workers<1:raise ValueError('Positive workers required')
    if limit:jobs=jobs[:limit]
    import torch
    torch.set_num_threads(1)
    from experiments.training.paper_vdma.run_expanded_study import evaluate_checkpoint
    lookup={m['id']:m for m in manifest['models']};out=bundle/'results'/f'part_{part}';out.mkdir(parents=True,exist_ok=True)
    provenance=dict(host=platform.node(),platform=platform.platform(),python=sys.version,
        torch=str(torch.__version__),numpy=importlib.metadata.version('numpy'),code_root=str(bundle),part=part,parts=parts,workers=workers,cpu_threads_per_worker=1)
    def one(job):
        dest=out/(job['id']+'.json')
        if dest.exists():validate_result(manifest,job,read(dest));return
        rival=bundle/lookup[job['rival']]['path'] if job['rival'] else None
        result=evaluate_checkpoint(bundle/lookup[job['model']]['path'],job['opponent'],job['pairs'],job['seed'],rival)
        model=lookup[job['model']];result.update(method=model['label'],training_seed=model['seed'],split='blind_test',worker_provenance=provenance)
        envelope=dict(bundle_id=manifest['bundle_id'],job_id=job['id'],result=result)
        validate_result(manifest,job,envelope);atomic(dest,envelope)
        print('completed',job['id'],result['games'],flush=True)
    with ThreadPoolExecutor(max_workers=workers) as pool:list(pool.map(one,jobs))
    verify(bundle)
    summary=dict(part=part,parts=parts,jobs=len(jobs),games=sum(2*j['pairs'] for j in jobs),output=str(out),provenance=provenance)
    atomic(out/'worker_status.json',summary);return summary

def merge(bundle,result_dirs,study):
    bundle=bundle.resolve();study=study.resolve();manifest=verify(bundle)
    if digest(study/'freeze_manifest.json')!=manifest['study_freeze_sha256']:raise ValueError('Wrong target study')
    config=read(study/'study_config.json')
    if config['test_pairs']!=manifest['test_pairs'] or config['test_seed']!=manifest['test_seed']:raise ValueError('Test budget/seeds differ; pilot cannot enter formal results')
    jobs={j['id']:j for j in manifest['jobs']};accepted={};duplicates=0
    for folder in result_dirs:
        for path in sorted(Path(folder).glob('*.json')):
            if path.name=='worker_status.json':continue
            envelope=read(path);job=jobs.get(envelope.get('job_id'))
            if job is None:raise ValueError('Unknown returned task: '+str(path))
            value=validate_result(manifest,job,envelope)
            if job['id'] in accepted:
                if outcomes(accepted[job['id']])!=outcomes(value):raise ValueError('Conflicting duplicate: '+job['id'])
                duplicates+=1;continue
            dest=study/job['folder']/job['filename']
            if dest.exists():
                old=read(dest);validate_result(manifest,job,dict(bundle_id=manifest['bundle_id'],job_id=job['id'],result=old))
                if outcomes(old)!=outcomes(value):raise ValueError('Existing local result conflicts')
            accepted[job['id']]=value
    # Validate every returned cell before writing any new official result.
    imported=0
    for key,value in accepted.items():
        job=jobs[key];dest=study/job['folder']/job['filename']
        if not dest.exists():atomic(dest,value);imported+=1
    summary=dict(bundle_id=manifest['bundle_id'],imported_cells=imported,returned_unique_cells=len(accepted),duplicate_returns=duplicates,
        missing_cells=sorted(set(jobs)-set(accepted)),complete=len(accepted)==len(jobs),games=sum(v['games'] for v in accepted.values()))
    atomic(study/'distributed_imports'/(manifest['bundle_id']+'.json'),summary);return summary

def main():
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='command',required=True)
    e=sub.add_parser('export');e.add_argument('--study',type=Path,required=True);e.add_argument('--out',type=Path,required=True);e.add_argument('--reference-only',action='store_true');e.add_argument('--pairs',type=int)
    r=sub.add_parser('run');r.add_argument('--bundle',type=Path,default=Path('.'));r.add_argument('--part',type=int,required=True);r.add_argument('--parts',type=int,required=True);r.add_argument('--workers',type=int,default=1);r.add_argument('--limit',type=int,default=0)
    m=sub.add_parser('merge');m.add_argument('--bundle',type=Path,required=True);m.add_argument('--results',type=Path,nargs='+',required=True);m.add_argument('--study',type=Path,required=True)
    a=p.parse_args()
    if a.command=='export':result=export(a.study,a.out,a.reference_only,a.pairs)
    elif a.command=='run':result=run(a.bundle,a.part,a.parts,a.workers,a.limit)
    else:result=merge(a.bundle,a.results,a.study)
    print(json.dumps(result,indent=2))

if __name__=='__main__':main()
