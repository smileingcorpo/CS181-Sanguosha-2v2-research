"""Plot paired v0.2 probability compatibility matches (small search smoke excluded)."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=Path('generated_data/card_expansion_20261214'))
    a=p.parse_args()
    rows=[json.loads(line) for line in (a.root/'benchmark/games.jsonl').read_text().splitlines()]
    rng=np.random.default_rng(20261214)
    statistics=[]
    for group in (1,2):
        subset=[r for r in rows if r['group']==group]
        grouped=defaultdict(list)
        for r in subset:grouped[r['seed']].append(float(r['result']=='win'))
        if not grouped or any(len(v)!=2 for v in grouped.values()):
            raise ValueError('Expected complete swapped-team seed pairs')
        values=np.array([sum(v)/2 for v in grouped.values()])
        draws=values[rng.integers(0,len(values),size=(10000,len(values)))].mean(axis=1)
        statistics.append(dict(candidate=subset[0]['candidate'],win_rate=float(values.mean()),
                               seed_pairs=len(values),paired_bootstrap95=np.quantile(draws,[.025,.975]).tolist()))
    out=a.root/'analysis';out.mkdir(parents=True,exist_ok=True)
    (out/'paired_statistics.json').write_text(json.dumps(statistics,indent=2),encoding='utf-8')
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.spines.top':False,
                         'axes.spines.right':False,'pdf.fonttype':42})
    fig,ax=plt.subplots(figsize=(6.2,4.4))
    fig.subplots_adjust(bottom=.24,top=.88,left=.18,right=.97)
    x=np.arange(2)
    means=np.array([s['win_rate'] for s in statistics])*100
    low=np.array([s['paired_bootstrap95'][0] for s in statistics])*100
    high=np.array([s['paired_bootstrap95'][1] for s in statistics])*100
    ax.errorbar(x,means,yerr=np.array([means-low,high-means]),fmt='o',markersize=8,capsize=5,
                color='#245d87',linewidth=1.6)
    ax.axhline(50,color='#777777',linestyle='--',linewidth=1)
    ax.set(xticks=x,xticklabels=['Visible state','State + known history'],ylim=(20,80),xlim=(-.4,1.4),
           ylabel='Win rate vs deck-prior rule (%)',title='Expanded rules v0.2')
    ax.grid(axis='y',alpha=.2)
    for i,m in enumerate(means):ax.annotate(f'{m:.0f}%',(i,m),xytext=(10,1),textcoords='offset points')
    fig.text(.5,.04,'100 games per policy | 50 paired seeds\nPaired bootstrap 95% CI',
             ha='center',fontsize=8,color='#555555',linespacing=1.6)
    for suffix in ('png','pdf'):fig.savefig(out/f'probability_compatibility.{suffix}',dpi=200)
    plt.close(fig)


if __name__=='__main__':main()
