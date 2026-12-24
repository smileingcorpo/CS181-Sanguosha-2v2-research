"""Validate and plot the paired v0.3 physical-probability benchmark."""
from pathlib import Path
import argparse
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def generate(root):
    root=Path(root)
    audit=json.loads((root/'audit.json').read_text(encoding='utf-8'))
    summary=json.loads((root/'summary.json').read_text(encoding='utf-8'))
    if not audit.get('passed') or not summary.get('complete'):
        raise ValueError('Cannot plot an incomplete or unaudited study')
    groups=summary['groups']
    group_ids={group['id'] for group in groups}
    known_labels={
        'physical_probability_vs_fixed':'Physical probability vs Fixed rules',
        'physical_probability_vs_probability':'Physical probability vs Probability + score',
        'joint_aoe_vs_physical_probability':'Joint AOE vs Physical probability',
        'joint_aoe_vs_fixed':'Joint AOE vs Fixed rules',
    }
    if not group_ids or not group_ids.issubset(known_labels):
        raise ValueError('Unexpected comparison set')
    groups=sorted(groups,key=lambda g:g['id'])
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,
                         'axes.spines.top':False,'axes.spines.right':False,
                         'pdf.fonttype':42,'svg.fonttype':'none'})
    fig,ax=plt.subplots(figsize=(6.4,4.2),layout='constrained')
    y=list(range(len(groups)))
    values=[100*g['win_rate'] for g in groups]
    low=[100*g['paired_bootstrap95'][0] for g in groups]
    high=[100*g['paired_bootstrap95'][1] for g in groups]
    ax.errorbar(values,y,xerr=[[v-l for v,l in zip(values,low)],
                               [h-v for v,h in zip(values,high)]],
                fmt='o',color='#245d87',capsize=5,linewidth=1.8,markersize=8)
    ax.axvline(50,color='#777777',linestyle='--',linewidth=1)
    ax.set(yticks=y,yticklabels=[known_labels[g['id']] for g in groups],
           xlim=(20,80),xlabel='Win rate (%)',title='v0.3 | Joint physical-card inference')
    ax.grid(axis='x',alpha=.2)
    for value,yy in zip(values,y):
        ax.annotate(f'{value:.0f}%',(value,yy),xytext=(0,12),
                    textcoords='offset points',ha='center',fontsize=9)
    analysis=root/'analysis';analysis.mkdir(exist_ok=True)
    for suffix in ('png','pdf'):
        fig.savefig(analysis/f'paired_win_rates.{suffix}',dpi=220,bbox_inches='tight')
    plt.close(fig)
    return {'passed':True,'games':summary['completed_games'],'seed_pairs':sum(g['seed_pairs'] for g in groups),
            'figures':['analysis/paired_win_rates.png','analysis/paired_win_rates.pdf']}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,required=True)
    args=parser.parse_args()
    print(json.dumps(generate(args.root),indent=2))


if __name__=='__main__':main()
