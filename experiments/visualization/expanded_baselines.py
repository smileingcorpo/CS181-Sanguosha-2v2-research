"""Audit a completed expanded baseline study; plot paired comparisons."""
from collections import Counter, defaultdict
from pathlib import Path
import argparse
import hashlib
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from experiments.evaluation.expanded_baselines import groups, audit_pair, summarize

LABELS={'random':'Random','fixed':'Fixed rules','probability':'Probability + score',
        'search':'Sampled minimax','prior':'Deck-prior + score'}
ORDER=('random','fixed','probability','search')


def directional_blocks(rows, candidate, opponent):
    relevant=[r for r in rows if {r['policy_a'],r['policy_b']}=={candidate,opponent}]
    by_seed=defaultdict(dict)
    for r in relevant:
        team=r['team_a'] if r['policy_a']==candidate else 1-r['team_a']
        key=(r['seed'],team)
        if team in by_seed[r['seed']]:raise ValueError('Duplicate seed/team matchup')
        by_seed[r['seed']][team]=float(r['winner']==team) if r['winner'] is not None else 0.
    if not by_seed or any(set(v)!={0,1} for v in by_seed.values()):raise ValueError('Incomplete swapped team coverage')
    return {seed:sum(v.values())/2 for seed,v in by_seed.items()}


def interval(values,rng):
    v=np.array(values,dtype=float)
    draws=v[rng.integers(0,len(v),size=(10000,len(v)))].mean(axis=1)
    return np.quantile(draws,[.025,.975]).tolist()


def generate(root):
    root=Path(root);out=root/'analysis';out.mkdir(exist_ok=True)
    manifest=json.loads((root/'manifest.json').read_text(encoding='utf-8'));config=manifest['config']
    summary=json.loads((root/'summary.json').read_text(encoding='utf-8'))
    if not summary['complete']:raise ValueError('Study still running')
    records=[]
    for g in groups():
        for i in range(config['pairs']):
            seed=config['seed']+i
            record=json.loads((root/'pairs'/g['id']/f'{seed}.json').read_text())
            audit_pair(record,g,seed,config);records.append(record)
    expected=len(groups())*config['pairs']*2
    rows=[r for p in records for r in p['rows']]
    exported=[json.loads(s) for s in (root/'games.jsonl').read_text().splitlines()]
    key=lambda r:(r['group'],r['seed'],r['team_a'])
    if sorted(rows,key=key)!=sorted(exported,key=key):raise ValueError('Aggregate games differ from atomic pairs')
    recomputed=summarize(records,config,True)
    # The original parallel run bootstrapped completion-order blocks. Keep its
    # report intact and audit all other fields, then publish a seed-sorted report.
    interval_changes=[]
    old_check=json.loads(json.dumps(summary));new_check=json.loads(json.dumps(recomputed))
    for old,new in zip(old_check['groups'],new_check['groups']):
        for key in ('paired_bootstrap95','score_bootstrap95'):
            original=old.pop(key);corrected=new.pop(key)
            if original!=corrected:
                interval_changes.append({'group':old['id'],'field':key,
                                         'original':original,'seed_sorted':corrected})
    if old_check!=new_check:raise ValueError('Counts/rates/timing differ from saved paired files')
    (out/'seed_sorted_summary.json').write_text(json.dumps(recomputed,indent=2),encoding='utf-8')
    summary=recomputed
    mismatches=[]
    for name,digest in manifest['source_sha256'].items():
        p=root/'source_snapshot'/name
        if not p.exists() or hashlib.sha256(p.read_bytes()).hexdigest()!=digest:mismatches.append(name)
    if mismatches:raise ValueError(f'Frozen sources changed: {mismatches}')
    rng=np.random.default_rng(20261215)
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,
                         'axes.spines.right':False,'pdf.fonttype':42,'svg.fonttype':'none'})
    def save(fig,name):
        for suffix in ('png','pdf'):fig.savefig(out/f'{name}.{suffix}',dpi=220,bbox_inches='tight')
        plt.close(fig)
    matrix=np.full((4,4),np.nan)
    for i,candidate in enumerate(ORDER):
        for j,opponent in enumerate(ORDER):
            if i!=j:matrix[i,j]=100*np.mean(list(directional_blocks(rows,candidate,opponent).values()))
    fig,ax=plt.subplots(figsize=(7.4,5.3),layout='constrained')
    image=ax.imshow(np.ma.masked_invalid(matrix),vmin=0,vmax=100,cmap='RdBu')
    ax.set_xticks(range(4),[LABELS[p] for p in ORDER],rotation=18,ha='right')
    ax.set_yticks(range(4),[LABELS[p] for p in ORDER]);ax.set(xlabel='Opponent',ylabel='Candidate',title='Expanded 2v2 | win rate (%)')
    for i in range(4):
        for j in range(4):
            value=matrix[i,j]
            ax.text(j,i,'-' if np.isnan(value) else f'{value:.0f}',ha='center',va='center',
                    color='white' if not np.isnan(value) and abs(value-50)>28 else '#182633',fontsize=13)
    fig.colorbar(image,ax=ax,shrink=.78,label='Win rate (%)')
    save(fig,'round_robin_win_rates')
    fig,axes=plt.subplots(1,2,figsize=(9,4.4),sharey=True)
    fig.subplots_adjust(bottom=.25,left=.08,right=.98,wspace=.12,top=.85)
    estimates=[]
    for ax,opponent in zip(axes,('random','fixed')):
        candidates=[p for p in ('fixed','probability','search') if p!=opponent]
        means=[];lower=[];upper=[]
        for c in candidates:
            blocks=directional_blocks(rows,c,opponent);m=float(np.mean(list(blocks.values())));ci=interval(list(blocks.values()),rng)
            means.append(m*100);lower.append(ci[0]*100);upper.append(ci[1]*100)
            estimates.append({'candidate':c,'opponent':opponent,'win_rate':m,'paired_bootstrap95':ci})
        x=np.arange(len(candidates));means=np.array(means)
        ax.errorbar(x,means,yerr=[means-np.array(lower),np.array(upper)-means],fmt='o',capsize=5,color='#285f88')
        ax.set(xticks=x,xticklabels=[LABELS[c].replace(' + ',' +\n') for c in candidates],ylim=(-4,104),title='vs '+LABELS[opponent])
        ax.tick_params(axis='x',labelrotation=15);ax.axhline(50,ls='--',color='#888888',lw=1);ax.grid(axis='y',alpha=.18)
        for i,m in enumerate(means):ax.annotate(f'{m:.0f}%',(i,m),xytext=(7,-14),textcoords='offset points',fontsize=9)
    axes[0].set_ylabel('Win rate (%)')
    fig.text(.5,.025,f'{config["pairs"]*2} games per matchup | paired bootstrap 95% CI',ha='center',fontsize=9)
    save(fig,'shared_opponents')
    main=[g for g in summary['groups'] if g['purpose']=='main']
    fig,ax=plt.subplots(figsize=(7.6,4.5))
    fig.subplots_adjust(bottom=.15,right=.70,top=.91)
    for group in main:
        blocks=directional_blocks(rows,group['a'],group['b'])
        values=np.array([blocks[k] for k in sorted(blocks)])
        ax.plot(np.arange(1,len(values)+1),100*np.cumsum(values)/np.arange(1,len(values)+1),
                lw=1.5,label=LABELS[group['a']]+' vs '+LABELS[group['b']])
    ax.set(xlabel='Completed seed pairs',ylabel='Cumulative win rate (%)',ylim=(-2,102),title='Paired round robin | accumulation')
    ax.grid(alpha=.2);ax.legend(loc='center left',bbox_to_anchor=(1.01,.5),frameon=False,fontsize=8)
    save(fig,'cumulative_win_rates')
    # A matched contrast uses the same seeds, same candidate teams and same rival.
    contrasts=[]
    for opponent in ('random','fixed'):
        search=directional_blocks(rows,'search',opponent);prob=directional_blocks(rows,'probability',opponent)
        if set(search)!=set(prob):raise ValueError('Common opponent seeds differ')
        diff=[search[s]-prob[s] for s in sorted(search)]
        contrasts.append({'candidate':'search','reference':'probability','opponent':opponent,
                          'win_rate_difference':float(np.mean(diff)),'paired_bootstrap95':interval(diff,rng)})
    control=[]
    for c,opponent in (('probability','prior'),('prior','fixed')):
        values=list(directional_blocks(rows,c,opponent).values())
        control.append({'candidate':c,'opponent':opponent,'win_rate':float(np.mean(values)),
                        'paired_bootstrap95':interval(values,rng)})
    phases=Counter();uses=Counter()
    for row in rows:
        phases.update(row['phases'])
        for usage in row['active_uses'].values():uses.update(usage)
    analysis={'games':len(rows),'seed_pairs':len(records),'ruleset':config['ruleset'],
              'common_opponent_estimates':estimates,'matched_search_minus_probability':contrasts,
              'controls':control,'active_card_uses':dict(uses),'decision_phases':dict(phases),
              'interpretation':'Initial fixed-parameter study; not time-matched. Descriptive intervals are not corrected for multiple comparisons. Empirical degenerate intervals do not imply certainty.'}
    (out/'comparisons.json').write_text(json.dumps(analysis,indent=2),encoding='utf-8')
    (out/'audit.json').write_text(json.dumps({'passed':True,'games':len(rows),'expected_games':expected,
         'pairs':len(records),'frozen_sources_verified':len(manifest['source_sha256']),
         'counts_rates_timing_match':True,'bootstrap_block_order_corrections':interval_changes,'aggregate_export_matches':True},indent=2),encoding='utf-8')
    return analysis


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,required=True);a=p.parse_args()
    print(json.dumps(generate(a.root),indent=2))


if __name__=='__main__':main()
