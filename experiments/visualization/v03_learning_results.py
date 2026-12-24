import argparse
import json
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
def make_learning(root):
    fig,ax=plt.subplots(figsize=(7,4))
    for name,label,color in [('mappo_seed731','MAPPO','#1769aa'),('vdma_seed731','VDMA','#d95f02')]:
        path=root/'formal'/name/'evaluations.jsonl'
        if not path.exists():continue
        rows=[json.loads(line) for line in path.read_text(encoding='utf-8').splitlines() if line]
        rows=[row for row in rows if row.get('split')=='validation']
        ax.plot([row['steps']/1000 for row in rows],[row['win_rate'] for row in rows],marker='o',label=label,color=color)
    ax.axhline(.5,color='#555',lw=.8,ls='--')
    ax.set(xlabel='Training decisions (thousand)',ylabel='Win rate',ylim=(0,1))
    ax.grid(alpha=.2);ax.legend(frameon=False);fig.tight_layout()
    fig.savefig(root/'learning_curve.png',dpi=220);fig.savefig(root/'learning_curve.pdf');plt.close(fig)
def make_matrix(root):
    folder=root/'formal_benchmark'
    if not (folder/'manifest.json').exists():return
    config=json.loads((folder/'manifest.json').read_text(encoding='utf-8'))
    names=config['policies'];matrix=np.full((len(names),len(names)),np.nan)
    for group in config['groups']:
        summary=json.loads((folder/('summary_'+group['id']+'.json')).read_text(encoding='utf-8'))
        i,j=names.index(group['a']),names.index(group['b'])
        matrix[i,j]=summary['win_rate'];matrix[j,i]=1-summary['win_rate']
    fig,ax=plt.subplots(figsize=(6.4,5.2));image=ax.imshow(matrix,vmin=0,vmax=1,cmap='RdYlBu')
    ax.set_xticks(range(len(names)),names);ax.set_yticks(range(len(names)),names)
    ax.set_xlabel('Opponent');ax.set_ylabel('Candidate')
    for i in range(len(names)):
        for j in range(len(names)):
            if np.isfinite(matrix[i,j]):ax.text(j,i,f'{matrix[i,j]:.2f}',ha='center',va='center')
    fig.colorbar(image,ax=ax,label='Win rate');fig.tight_layout()
    fig.savefig(root/'round_robin_matrix.png',dpi=220);fig.savefig(root/'round_robin_matrix.pdf');plt.close(fig)
def make_sample_curve(root):
    folder=root/'formal_sample_sweep'
    rows=[]
    for count in (8,24,64,128):
        path=folder/f'summary_samples_{count}.json'
        if path.exists():
            summary=json.loads(path.read_text(encoding='utf-8'))
            low,high=summary['paired_bootstrap_95_ci']['win_rate']
            rows.append((count,summary['win_rate'],low,high))
    if not rows:return
    fig,ax=plt.subplots(figsize=(6.6,4.0))
    xs=np.array([r[0] for r in rows]); rates=np.array([r[1] for r in rows])
    errors=np.array([[r[1]-r[2] for r in rows],[r[3]-r[1] for r in rows]])
    ax.errorbar(xs,rates,yerr=errors,fmt='o-',color='#2166ac',capsize=4,lw=1.8,ms=5)
    ax.axhline(.5,color='#555',lw=.8,ls='--')
    ax.set(xlabel='Hidden-world samples per tactical decision',ylabel='Win rate',ylim=(0,1),xticks=xs)
    ax.grid(alpha=.2);fig.tight_layout()
    fig.savefig(root/'belief_sample_curve.png',dpi=220);fig.savefig(root/'belief_sample_curve.pdf');plt.close(fig)

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--root',type=Path,required=True);args=parser.parse_args()
    make_learning(args.root);make_matrix(args.root);make_sample_curve(args.root)
if __name__=='__main__':main()
