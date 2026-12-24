"""Compact publication-style plots for fixed-rule and equal-time experiments."""
import argparse
import json
from pathlib import Path


def plot_research(root,kind):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    root=Path(root);report=json.loads((root/'summary.json').read_text(encoding='utf-8'))
    summaries=report['summaries']
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'savefig.bbox':'tight'})
    opponents=('random','balanced','aggressive') if kind=='probability' else ('balanced','aggressive')
    fig,axes=plt.subplots(1,len(opponents),figsize=(4*len(opponents),3.6),sharey=True,squeeze=False)
    for ax,opponent in zip(axes[0],opponents):
        if kind=='probability':
            for style,color,label in [('original','#2166ac','Original'),('history_sensitive','#b2182b','History-sensitive')]:
                keys=[f'{style}/{mode} vs {opponent}' for mode in ('deck_prior','state_only','history_plus_state')]
                xs=np.arange(3)
                if not all(k in summaries for k in keys):continue
                rows=[summaries[k] for k in keys];ys=np.array([r['win_rate'] for r in rows])
                ax.plot(xs,ys,'o-',color=color,label=label)
                if all(r['paired_win_95_ci'] for r in rows):
                    intervals=np.array([r['paired_win_95_ci'] for r in rows])
                    ax.errorbar(xs,ys,yerr=np.maximum(0,np.stack((ys-intervals[:,0],intervals[:,1]-ys))),fmt='none',ecolor=color,capsize=3)
            ax.set_xticks(range(3),('Deck','State','State+history'));ax.set_xlabel('Evidence')
        else:
            for ev,color,label in [('hp_only','#1b9e77','HP'),('material','#d95f02','Material'),('tactical','#7570b3','Tactical')]:
                points=sorted((float(k.split('/')[1].split('s ')[0]),r) for k,r in summaries.items()
                              if k.startswith(ev+'/') and k.endswith('vs '+opponent))
                if not points:continue
                xs=np.array([x for x,r in points]);ys=np.array([r['win_rate'] for x,r in points])
                ax.plot(xs,ys,'o-',color=color,label=label)
                if all(r['paired_win_95_ci'] for x,r in points):
                    intervals=np.array([r['paired_win_95_ci'] for x,r in points])
                    ax.errorbar(xs,ys,yerr=np.maximum(0,np.stack((ys-intervals[:,0],intervals[:,1]-ys))),fmt='none',ecolor=color,capsize=3)
            ax.set_xscale('log');ax.set_xlabel('Soft budget (s / decision)')
        ax.set_title('vs '+opponent.capitalize());ax.set_ylim(0,1);ax.grid(alpha=.2)
    axes[0,0].set_ylabel('Win rate');handles,labels=axes[0,0].get_legend_handles_labels()
    if handles:axes[0,-1].legend(handles,labels,frameon=False)
    fig.tight_layout()
    for suffix in ('png','pdf'):fig.savefig(root/f'{kind}_comparison.{suffix}',dpi=200)
    plt.close(fig)
    if kind=='search' and (root/'search_diagnostics.json').exists():
        diagnostics=json.loads((root/'search_diagnostics.json').read_text())
        fig,axes=plt.subplots(1,2,figsize=(8,3.4),sharey=True)
        for ax,opponent in zip(axes,opponents):
            for ev,color in [('hp_only','#1b9e77'),('material','#d95f02'),('tactical','#7570b3')]:
                points=sorted((float(k.split('/')[1].split('s ')[0]),r['fallback_rate']) for k,r in diagnostics.items()
                              if k.startswith(ev+'/') and k.endswith('vs '+opponent))
                if points:ax.plot([x for x,y in points],[y for x,y in points],'o-',color=color,label=ev.replace('_',' '))
            ax.set(xscale='log',xlabel='Soft budget (s / decision)',title='vs '+opponent,ylim=(0,1));ax.grid(alpha=.2)
        axes[0].set_ylabel('Fixed-rule fallback rate');axes[-1].legend(frameon=False);fig.tight_layout()
        for suffix in ('png','pdf'):fig.savefig(root/f'search_fallback.{suffix}',dpi=200)
        plt.close(fig)



def plot_probability_diagnostics(root):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    root=Path(root)
    data=json.loads((root/'information_diagnostics.json').read_text())
    modes=('deck_prior','state_only','history_plus_state')
    fig,axes=plt.subplots(1,2,figsize=(8,3.6))
    for style,color,label in [('original','#2166ac','Original'),('history_sensitive','#b2182b','History-sensitive')]:
        nstates=0;changes=[0,0];sums={m:[0.,0] for m in modes}
        for group,row in data.items():
            if not group.startswith(style+'/'):continue
            c=row['counts'];nstates+=c.get('audit_states',0)
            changes[0]+=c.get('prior_vs_state_changed_action',0);changes[1]+=c.get('state_vs_history_changed_action',0)
            for m in modes:
                sums[m][0]+=row['brier'][m]['sum'];sums[m][1]+=row['brier'][m]['n']
        axes[0].plot(range(3),[sums[m][0]/max(1,sums[m][1]) for m in modes],'o-',color=color,label=label)
        axes[1].plot(range(2),[100*x/max(1,nstates) for x in changes],'o-',color=color,label=label)
    axes[0].set_xticks(range(3),('Deck','State','State+history'));axes[0].set(xlabel='Evidence',ylabel='Brier score (lower is better)')
    axes[1].set_xticks(range(2),('Deck to State','State to History'));axes[1].set(ylabel='Changed actions (%)',ylim=(0,None))
    for ax in axes:ax.grid(alpha=.2)
    axes[1].legend(frameon=False);fig.tight_layout()
    for suffix in ('png','pdf'):fig.savefig(root/f'probability_diagnostics.{suffix}',dpi=200)
    plt.close(fig)


def plot_sample_sweep(roots,out,budget=.1):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    roots=[Path(r) for r in roots];out=Path(out);out.mkdir(parents=True,exist_ok=True)
    configs=[json.loads((r/'config.json').read_text()) for r in roots]
    # Use only matching rules/source, game seeds, depth caps and evaluators.
    reference=configs[0]
    for config in configs:
        if config['source_sha256']!=reference['source_sha256']:raise ValueError('Sampling comparison source mismatch')
        for key in ('pairs','seed','max_depth','evaluators','opponents'):
            if config['config'][key]!=reference['config'][key]:raise ValueError('Sampling comparison config mismatch: '+key)
        if budget not in config['config']['budgets']:raise ValueError('Requested common budget missing')
    studies=sorted((c['config']['samples'],json.loads((r/'summary.json').read_text()),
                    json.loads((r/'search_diagnostics.json').read_text())) for c,r in zip(configs,roots))
    if len({n for n,_,_ in studies})!=len(studies):raise ValueError('Duplicate sampling counts')
    if any(report['status']!='complete' for n,report,d in studies):raise ValueError('Sampling experiments not complete')
    fig,axes=plt.subplots(2,2,figsize=(8.4,6.4),sharex=True)
    for column,opponent in enumerate(('balanced','aggressive')):
        for ev,color,label in [('hp_only','#1b9e77','HP'),('material','#d95f02','Material'),('tactical','#7570b3','Tactical')]:
            key=f'{ev}/{budget:g}s vs {opponent}'
            xs=[n for n,r,d in studies];ys=np.array([r['summaries'][key]['win_rate'] for n,r,d in studies])
            intervals=[r['summaries'][key]['paired_win_95_ci'] for n,r,d in studies]
            axes[0,column].plot(xs,ys,'o-',color=color,label=label)
            if all(intervals):
                ci=np.array(intervals)
                axes[0,column].errorbar(xs,ys,yerr=np.maximum(0,np.stack((ys-ci[:,0],ci[:,1]-ys))),fmt='none',ecolor=color,capsize=3)
            axes[1,column].plot(xs,[d[key]['fallback_rate'] for n,r,d in studies],'o-',color=color,label=label)
        axes[0,column].set_title('vs '+opponent.capitalize())
        for row in range(2):
            axes[row,column].set_ylim(0,1);axes[row,column].grid(alpha=.2)
        axes[1,column].set_xlabel('Sampled hidden worlds');axes[1,column].set_xticks(xs)
    axes[0,0].set_ylabel('Win rate');axes[1,0].set_ylabel('Fixed-rule fallback rate')
    axes[0,1].legend(frameon=False);fig.suptitle(f'{budget:g} s / decision');fig.tight_layout()
    for suffix in ('png','pdf'):fig.savefig(out/f'sample_count_comparison.{suffix}',dpi=200)
    plt.close(fig)
    import hashlib
    (out/'provenance.json').write_text(json.dumps({'roots':[str(r.resolve()) for r in roots],'budget':budget,
        'source_sha256':reference['source_sha256'],
        'plotter_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()},indent=2),encoding='utf-8')


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,required=True)
    p.add_argument('--kind',choices=('probability','search','probability_diagnostics','search_samples'),required=True)
    p.add_argument('--sample-roots',type=Path,nargs='+');p.add_argument('--budget',type=float,default=.1)
    p.add_argument('--wait',action='store_true',help='Wait for sample studies and their final diagnostics')
    a=p.parse_args()
    if a.kind=='search_samples':
        if not a.sample_roots:p.error('--sample-roots is required')
        if a.wait:
            import time
            while True:
                states=[json.loads((r/'summary.json').read_text())['status'] if (r/'summary.json').exists() else 'queued' for r in a.sample_roots]
                if any(x in ('failed','interrupted') for x in states):raise RuntimeError('A sample study stopped')
                if all(x=='complete' for x in states) and all((r/'search_diagnostics.json').exists() for r in a.sample_roots):break
                time.sleep(60)
        plot_sample_sweep(a.sample_roots,a.root,a.budget)
    elif a.kind=='probability_diagnostics':plot_probability_diagnostics(a.root)
    else:plot_research(a.root,a.kind)


if __name__=='__main__':main()
