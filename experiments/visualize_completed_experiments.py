"""Render reproducible figures from completed experiment reports, without rerunning games."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
from matplotlib import font_manager

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'generated_data'
OUT = ROOT / 'docs' / 'figures' / 'experiment_results_20261210'
OUT.mkdir(parents=True, exist_ok=True)
fonts = {f.name for f in font_manager.fontManager.ttflist}
plt.rcParams.update({'font.sans-serif': [next((x for x in ('Microsoft YaHei','SimHei','Noto Sans CJK SC') if x in fonts), 'DejaVu Sans')],
                     'axes.unicode_minus': False, 'svg.fonttype': 'none', 'pdf.fonttype': 42,
                     'font.size': 11, 'axes.spines.top': False, 'axes.spines.right': False,
                     'figure.facecolor': 'white', 'axes.axisbelow': True})
BLUE, ORANGE, GREEN = '#2878b5', '#e47830', '#38956a'
CARDS = {'kill':'杀', 'dodge':'闪', 'peach':'桃', 'draw2':'无中生有', 'dismantle':'过河拆桥',
         'steal':'顺手牵羊', 'weapon':'武器', 'offensive_horse':'进攻马', 'defensive_horse':'防御马'}
POLICIES = {'random':'随机', 'weak':'弱规则', 'balanced':'均衡', 'aggressive':'进攻', 'defensive':'防守', 'calibrated':'校准'}

def load(path):
    return json.loads((DATA / path).read_text(encoding='utf-8'))

def save(fig, name):
    fig.savefig(OUT / (name + '.png'), dpi=200, bbox_inches='tight')
    fig.savefig(OUT / (name + '.svg'), bbox_inches='tight')
    fig.savefig(OUT / (name + '.pdf'), bbox_inches='tight')
    plt.close(fig)
    print(name, flush=True)

def finish(ax):
    ax.grid(axis='x', alpha=.18)
    ax.spines[['top','right']].set_visible(False)

def pair_plot(filename, fig_name, title, key_prefix=''):
    data = load(filename)['matchups']
    modes = {'deck_prior':'牌堆先验', 'state_only':'当前状态', 'history_plus_state':'状态＋历史',
             'default_prior_only':'默认·牌堆先验', 'default_full':'默认·完整推断',
             'mixed_fast_prior_only':'调整·牌堆先验', 'mixed_fast_full':'调整·完整推断',
             'random':'随机'}
    def name(x):
        for suffix,label in [('_threat_emphasis','·威胁加权'),('_standard','·标准')]:
            if x.endswith(suffix): return modes.get(x[:-len(suffix)], x[:-len(suffix)])+label
        return modes.get(x,x)
    vals=list(data.values()); fig,ax=plt.subplots(figsize=(9,max(3.5,len(vals)*.46+1.8)),layout='constrained')
    y=np.arange(len(vals)); ax.axvline(.5,color='#888888',lw=1,ls='--')
    for i,v in enumerate(vals):
        score=v['a_score_rate']; ci=v['paired_seed_score_95_ci']
        ax.plot(ci,[i,i],color=BLUE,lw=2); ax.scatter(score,i,color=BLUE,s=34,zorder=3)
        ax.text(1.025,i,f'{score:.0%}',va='center',fontsize=10)
    ax.set_yticks(y,[f"{name(v.get('a_mode',v.get('a')))}  vs  {name(v.get('b_mode',v.get('b')))}" for v in vals])
    ax.invert_yaxis(); ax.set_xlim(0,1.12); ax.set_xlabel('先列策略得分率（胜1 / 平0.5 / 负0）')
    ax.xaxis.set_major_formatter(PercentFormatter(1)); ax.set_title(title + '  ·  每组100局'); finish(ax)
    save(fig,fig_name)

pair_plot('probability_prior_evidence_experiment_20261208.json','01_probability_evidence','概率信息来源对战')
pair_plot('probability_inference_ablation_20261208.json','02_inference_ablation','推断与参数消融')
pair_plot('scoring_inference_ablation_20261208.json','03_scoring_ablation','评分与信息来源消融')

# Existing cross-validation and independent policy-domain evaluations; no uncertainty inferred from rows.
for filename,figure,title in [('all_card_belief_5fold.json','04_card_brier_random_cv','随机策略数据 · 5折交叉验证 · 500局'),
                              ('all_card_agent_policy_train_cv.json','05_card_brier_agent_cv','智能体策略数据 · 5折交叉验证'),
                              ('agent_calibrator_holdout.json','06_card_brier_policy_holdout','智能体策略留出集 · 200局'),
                              ('agent_calibrator_domain_holdout.json','07_card_brier_domain_holdout','独立策略域留出集 · 200局')]:
    d=load(filename); names=list(d['cards']); raw=[]; cal=[]
    for c in names:
        v=d['cards'][c]; m=v.get('out_of_fold_metrics',v)
        raw.append(m['raw']['brier']); cal.append(m.get('platt',m.get('calibrated'))['brier'])
    fig,ax=plt.subplots(figsize=(9,4.7),layout='constrained'); x=np.arange(len(names)); w=.36
    ax.bar(x-w/2,raw,w,label='原始概率',color=BLUE); ax.bar(x+w/2,cal,w,label='Platt校准',color=ORANGE)
    ax.set_xticks(x,[CARDS.get(c,c) for c in names],rotation=25,ha='right'); ax.set_ylabel('Brier 分数（越低越好）')
    ax.set_title(title); ax.legend(frameon=False,ncol=2); ax.grid(axis='y',alpha=.18); save(fig,figure)

for filename,figure,title,methods in [
 ('probability_contextual_v2_5fold.json','08_context_probability','状态特征校准 · 5折 · 100局',[('raw','原始'),('platt','Platt'),('contextual','状态特征')]),
 ('probability_known_card_v3_5fold.json','09_known_probability','已知手牌信息 · 5折 · 500局',[('v1_raw','原始'),('v1_platt','原始＋校准'),('known_raw','已知牌'),('known_platt','已知牌＋校准')])]:
    d=load(filename); names=list(d['cards']); fig,ax=plt.subplots(figsize=(7.2,4.5),layout='constrained')
    x=np.arange(len(names)); w=.76/len(methods)
    for i,(key,label) in enumerate(methods):
        ax.bar(x+(i-(len(methods)-1)/2)*w,[d['cards'][c]['out_of_fold_metrics'][key]['brier'] for c in names],w,label=label)
    ax.set_xticks(x,[CARDS.get(c,c) for c in names]); ax.set_ylabel('Brier 分数（越低越好）'); ax.set_title(title)
    ax.legend(frameon=False,ncol=2); ax.grid(axis='y',alpha=.18); save(fig,figure)

r=load('round_robin_longrun.json'); names=r['policies']; matrix=np.full((len(names),len(names)),np.nan)
for v in r['matchups']:
    i=names.index(v['agent_a']); j=names.index(v['agent_b']); matrix[i,j]=v['a_score_rate']; matrix[j,i]=1-v['a_score_rate']
fig,ax=plt.subplots(figsize=(7.8,6.1),layout='constrained'); im=ax.imshow(matrix,cmap='RdBu',vmin=0,vmax=1)
for i in range(len(names)):
 for j in range(len(names)):
    if not np.isnan(matrix[i,j]): ax.text(j,i,f'{matrix[i,j]:.0%}',ha='center',va='center',color='white' if abs(matrix[i,j]-.5)>.3 else '#222')
ax.set_xticks(range(len(names)),[POLICIES.get(n,n) for n in names]); ax.set_yticks(range(len(names)),[POLICIES.get(n,n) for n in names])
ax.set(xlabel='对手',ylabel='统计对象',title='规则策略循环赛 · 每组300局'); fig.colorbar(im,ax=ax,format=PercentFormatter(1),shrink=.85,label='得分率')
save(fig,'10_round_robin')

r=load('search_tree_longrun_20261209/aligned_summary.json'); fig,(ax,bx)=plt.subplots(1,2,figsize=(10,4.2),layout='constrained')
ss=r['summaries']; ds=range(1,6); values=[ss[f'd{d}_material']['win_rate'] for d in ds]
lo=[ss[f'd{d}_material']['paired_bootstrap_95_ci']['win_rate'][0] for d in ds]; hi=[ss[f'd{d}_material']['paired_bootstrap_95_ci']['win_rate'][1] for d in ds]
ax.plot(list(ds),values,'o-',color=BLUE,lw=2); ax.fill_between(list(ds),lo,hi,color=BLUE,alpha=.15)
ax.yaxis.set_major_formatter(PercentFormatter(1)); ax.set(ylim=(0,1),xticks=list(ds),xlabel='搜索深度（决策步）',ylabel='胜率')
bx.plot(list(ds),[ss[f'd{d}_material']['seconds_per_candidate_decision'] for d in ds],'o-',color=ORANGE,lw=2)
bx.set(xticks=list(ds),xlabel='搜索深度（决策步）',ylabel='每次决策耗时（秒）'); ax.grid(alpha=.16);bx.grid(alpha=.16)
fig.suptitle('搜索深度实验 · material评分 · 每组306局'); save(fig,'11_search_depth_and_time')

fig,ax=plt.subplots(figsize=(7,4),layout='constrained')
for i,(f,label) in enumerate([('belief_rollout_vs_balanced_20261208.json','固定规则对手'),('belief_rollout_vs_random_20261208.json','随机对手')]):
 d=load(f); v=next(iter(d['summaries'].values())); ci=v['paired_bootstrap_95_ci']['win_rate']; val=v['win_rate']
 ax.plot(ci,[i,i],color=BLUE,lw=2); ax.scatter(val,i,color=BLUE,s=40,zorder=3)
ax.set_yticks([0,1],['固定规则对手','随机对手']); ax.invert_yaxis();ax.set_xlim(0,1);ax.xaxis.set_major_formatter(PercentFormatter(1))
ax.set(xlabel='胜率',title='概率推断＋随机推演 · 探索性 · 每组20局');finish(ax);save(fig,'12_rollout_pilot')

r=load('heuristic_tuning_symmetric_validation.json'); agents=r['agents']; opponents=list(next(iter(agents.values())))
fig,ax=plt.subplots(figsize=(8,4.2),layout='constrained'); x=np.arange(len(opponents)); w=.35
for i,(agent,v) in enumerate(agents.items()):
 ax.bar(x+(i-.5)*w,[v[o]['score_rate'] for o in opponents],w,label={'baseline':'默认','mixed_fast':'调参候选'}.get(agent,agent))
ax.set_xticks(x,[POLICIES.get(o,o) for o in opponents]);ax.set_ylim(0,1);ax.yaxis.set_major_formatter(PercentFormatter(1))
ax.set(ylabel='得分率',title='启发式参数 · 留出种子验证 · 每组200局');ax.legend(frameon=False,ncol=2);ax.grid(axis='y',alpha=.18);save(fig,'13_heuristic_validation')

r=load('calibration_policy_ablation.json')['opponents']; fig,ax=plt.subplots(figsize=(7.5,3.8),layout='constrained')
for i,(o,v) in enumerate(r.items()):
 ax.plot(v['seed_block_95_ci'],[i,i],color=BLUE,lw=2);ax.scatter(v['paired_calibrated_minus_raw'],i,color=BLUE,s=35)
ax.axvline(0,ls='--',color='#888');ax.set_yticks(range(len(r)),[POLICIES.get(o,o) for o in r]);ax.invert_yaxis()
ax.xaxis.set_major_formatter(PercentFormatter(1));ax.set(xlabel='得分率差：校准 − 原始',title='校准对出牌效果的影响 · 每组300局');finish(ax);save(fig,'14_calibration_policy')

# Held-out calibration reliability: per-bin observed frequencies, not independent game-level intervals.
r=load('probability_calibration_holdout_2026.json'); fig,axs=plt.subplots(1,2,figsize=(8.8,4),layout='constrained')
for ax,card in zip(axs,('dodge','peach')):
 bins=[b for b in r['cards'][card]['calibrated_test_bins'] if b['count']]
 ax.plot([0,1],[0,1],ls='--',color='#999',lw=1)
 ax.scatter([b['mean_prediction'] for b in bins],[b['observed_rate'] for b in bins],
            s=[max(15,min(150,b['count']/9)) for b in bins],color=BLUE,alpha=.8)
 ax.set(xlim=(0,1),ylim=(0,1),title=CARDS[card],xlabel='预测概率',ylabel='实际持牌频率')
 ax.xaxis.set_major_formatter(PercentFormatter(1));ax.yaxis.set_major_formatter(PercentFormatter(1));ax.grid(alpha=.15)
fig.suptitle('概率校准曲线 · 留出20局');save(fig,'15_calibration_reliability')

fig,axs=plt.subplots(1,2,figsize=(9,4),layout='constrained')
for ax,filename,title in zip(axs,['threat_bonus_tuning.json','threat_bonus_tuning_wide.json'],['窄范围','宽范围']):
 rows=sorted(load(filename)['results'],key=lambda r:r['threat_target_bonus'])
 ax.plot([r['threat_target_bonus'] for r in rows],[r['score_rate_mean'] for r in rows],'o-',color=BLUE,lw=2)
 ax.set(title=title,xlabel='威胁加分系数',ylim=(.4,.65));ax.yaxis.set_major_formatter(PercentFormatter(1));ax.grid(alpha=.15)
axs[0].set_ylabel('对三个对手的平均得分率');fig.suptitle('威胁系数调参集 · 每对手60局');save(fig,'16_threat_tuning')

fig,axs=plt.subplots(1,2,figsize=(9,4),layout='constrained')
for ax,filename,title in zip(axs,['threat_bonus_validation.json','threat_bonus_validation_wide.json'],['系数 0.25','系数 3']):
 r=load(filename)['opponents']
 for i,(o,v) in enumerate(r.items()):
  p=v['paired_delta_tuned_minus_zero'];ax.plot(p['seed_block_95_ci'],[i,i],lw=2,color=BLUE);ax.scatter(p['mean'],i,color=BLUE,s=35)
 ax.axvline(0,ls='--',color='#999');ax.set_yticks(range(len(r)),[POLICIES.get(o,o) for o in r]);ax.invert_yaxis()
 ax.xaxis.set_major_formatter(PercentFormatter(1));ax.set(title=title,xlabel='得分率差：调整 − 基准');ax.grid(axis='x',alpha=.15)
fig.suptitle('威胁系数留出验证 · 每组200局');save(fig,'17_threat_validation')

r=load('scoring_comparison_audit_20261209.json')['standard_vs_emphasis_trace_comparisons']
fig,ax=plt.subplots(figsize=(8.5,3.6),layout='constrained'); y=np.arange(len(r)); w=.35
labels=['牌堆先验 vs 当前状态','牌堆先验 vs 状态＋历史','当前状态 vs 状态＋历史']
ax.barh(y-w/2,[v['changed_action_traces'] for v in r],w,color=BLUE,label='行动序列改变')
ax.barh(y+w/2,[v['changed_results'] for v in r],w,color=ORANGE,label='终局结果改变')
ax.set_yticks(y,labels);ax.invert_yaxis();ax.set(xlim=(0,100),xlabel='改变的对局数 / 100局',title='评分改动的回放审计');ax.legend(frameon=False,ncol=2);finish(ax);save(fig,'18_scoring_audit')

fig,ax=plt.subplots(figsize=(8,4),layout='constrained')
bench=[load('agent_benchmark_'+n) for n in ['random_500.json','balanced_150.json','aggressive_150.json','defensive_150.json']]
for i,v in enumerate(bench):
 ci=v['paired_seed_score_95_ci'];ax.plot(ci,[i,i],color=BLUE,lw=2);ax.scatter(v['score_rate'],i,s=35,color=BLUE)
 ax.text(1.02,i,f"{v['games']}局",va='center',fontsize=10)
ax.set_yticks(range(len(bench)),[POLICIES.get(v['opponent'],v['opponent']) for v in bench]);ax.invert_yaxis()
ax.set_xlim(0,1.18);ax.xaxis.set_major_formatter(PercentFormatter(1));ax.set(xlabel='得分率',title='固定评分智能体的基准对战');finish(ax);save(fig,'19_heuristic_benchmarks')

r=load('heuristic_tuning_validation.json'); agents=r['agents']; opponents=list(next(iter(agents.values())))
fig,ax=plt.subplots(figsize=(8,4.2),layout='constrained'); x=np.arange(len(opponents)); w=.35
for i,(agent,v) in enumerate(agents.items()):
 ax.bar(x+(i-.5)*w,[v[o]['score_rate'] for o in opponents],w,label={'baseline':'默认','mixed_safe':'调参候选'}.get(agent,agent))
ax.set_xticks(x,[POLICIES.get(o,o) for o in opponents]);ax.set_ylim(0,1);ax.yaxis.set_major_formatter(PercentFormatter(1))
ax.set(ylabel='得分率',title='早期启发式参数 · 留出验证 · 每组200局');ax.legend(frameon=False,ncol=2);ax.grid(axis='y',alpha=.18);save(fig,'20_heuristic_early_validation')

r=load('search_positions_20261209.json')['rows']; fig,(ax,bx)=plt.subplots(1,2,figsize=(9.5,4),layout='constrained')
for ev,label,color in [('material','体力与资源',BLUE),('hp_only','仅体力',ORANGE),('tactical','加入战术因素',GREEN)]:
 pts=[]
 for d in range(1,6):
  sub=[v for v in r if v['profile']==f'd{d}_{ev}']
  if sub: pts.append((d,sum(v['stats']['nodes'] for v in sub)/len(sub),sum(v['action']!=v['heuristic_action'] for v in sub)))
 ax.plot([p[0] for p in pts],[p[1] for p in pts],'o-',color=color,label=label)
 bx.plot([p[0] for p in pts],[p[2] for p in pts],'o-',color=color,label=label)
ax.set(xlabel='搜索深度',ylabel='平均搜索节点数',xticks=range(1,6));bx.set(xlabel='搜索深度',ylabel='与规则智能体动作不同的局面数',xticks=range(1,6),ylim=(0,20))
ax.grid(alpha=.16);bx.grid(alpha=.16);ax.legend(frameon=False,fontsize=9);fig.suptitle('相同局面决策检查 · 20个局面');save(fig,'21_search_positions')

r=load('probability_calibration_5fold_2026.json')['cards'];fig,ax=plt.subplots(figsize=(6.5,3.7),layout='constrained')
for i,c in enumerate(('dodge','peach')):
 v=r[c]['paired_game_bootstrap_brier_deltas']['calibrated_minus_raw'];ci=v['game_bootstrap_95_percent_interval']
 ax.plot(ci,[i,i],color=BLUE,lw=2);ax.scatter(v['mean_episode_brier_delta'],i,s=36,color=BLUE)
ax.axvline(0,color='#999',ls='--');ax.set_yticks([0,1],[CARDS[c] for c in ('dodge','peach')]);ax.invert_yaxis()
ax.set(xlabel='整局平均 Brier 差：校准 − 原始（越低越好）',title='基础概率校准 · 5折 · 100局');finish(ax);save(fig,'22_probability_v1_delta')

fig,axs=plt.subplots(1,2,figsize=(11,6),layout='constrained')
for ax,filename,title in zip(axs,['heuristic_tuning_train.json','heuristic_tuning_symmetric_train.json'],['早期搜索','对称配置搜索']):
 rows=load(filename)['ranking']; y=np.arange(len(rows))
 ax.barh(y,[v['fitness'] for v in rows],color=BLUE,alpha=.85)
 ax.set_yticks(y,[v['name'] for v in rows],fontsize=8);ax.invert_yaxis();ax.set_xlim(0,1)
 ax.xaxis.set_major_formatter(PercentFormatter(1));ax.set(title=title,xlabel='调参集适应度');ax.grid(axis='x',alpha=.15)
fig.suptitle('启发式参数搜索 · 调参集（非独立测试）');save(fig,'23_heuristic_tuning')
