# 新增延时锦囊评分调参与固定规则对照

## 目标与范围

延续`PROBABILITY_FIXED_DIAGNOSIS_20261221.md`：在保留原固定规则、推断、旧策略和引擎的前提下，为新增延时锦囊提供可配置评分，检验收益标尺与保留成本是否影响胜率。

本轮仅改智能体对兵粮寸断、乐不思蜀、闪电的估值，不改牌的张数、花色点数、距离、判定规则或实际伤害。不改杀、决斗和群体锦囊评分，不启动机器学习训练。

新策略依然是“概率推断＋手工评分＋固定优先级”，只是部分手工参数通过独立对局选定；不称为更准确的贝叶斯后验、不称为强化学习或最优策略。

## 实现文件

- `sgs2v2/agents/probability/tuned_fixed.py`：独立可选的新策略；`DelayedScoreParams`保存配置，`TunedProbabilityFixedAgent`为可运行智能体。
- `experiments/tuning/tune_delayed_fixed.py`：四阶段自动流程、选参、比赛、逐种子对检查点、统计与绘图。
- `tests/evaluation/test_delayed_fixed_tuning.py`：参数、数学边界、原版一致性、对照与选参协议测试。
- 旧实现`fixed.py`、`physical_agent.py`、`belief_fixed.py`、`fixed_ablation.py`均未改；新类通过继承提供显式可选策略，不覆盖旧版默认。

## 数学式与参数

对目标i，体力为h_i：

- 兵粮寸断：`S_supply(i) = (1 − P(梅花)) × [g_supply + 0.12×(4−h_i)] − C_eff(supply)`。
- 乐不思蜀：`S_indulgence(i) = (1 − P(红桃)) × [g_indulgence + 0.12×(4−h_i)] − 1.35`。
- 闪电：`S_lightning = 原近似循环传递期望收益 − c_lightning`，保留原收益算法，仅允许改变保留成本。

默认配置严格对应旧版：`g_supply=1.65, g_indulgence=2.0, c_lightning=0.75, supply_overflow=False`。零分仍按旧策略跳过，不调出牌阈值。

### 兵粮留牌成本修正

用H表示己方当前手牌、L表示当前体力（本规则的回合末手牌上限），每张牌的原保留值为v(c)。定义当前立刻结束出牌时最小预计弃牌损失：

`D(H,L) = H中价值最低的max(0, |H|−L)张牌的v之和`。

`C_eff(supply) = max(0, 1.25 − max(0, D(H,L) − D(H去掉一张兵粮,L)))`。

仅启用`supply_overflow`时对兵粮应用。未超限时成本仍是1.25；超限时也不是一律设零，要扣除“因此能少弃掉一张牌”的边际价值。例：如果少弃的只是价值1.0的杀，则有效成本为0.25；若兵粮本身是预计应弃掉的牌，则成本为0。所有计算只读己方手牌和公开体力。

这是当前局面的近视启发式：不预测后续抽牌/受伤/出牌，且v的排序不等同于固定规则KEEP排序；这些限制原样记录，不宣称精确动态机会成本。闪电的新成本也会进入D的牌值列表，但成本单因素对照采用旧默认闪电值。

## 事前固定的四阶段协议

每次战术决策64个联合隐藏世界样本、v0.3、4个worker。所有比赛中策略只接受合法观测。

1. **兵粮收益筛选：1000局。** g_supply在`[1.25,1.65,2.05,2.45,2.85]`中取值，其余均为旧默认，不启用成本修正。各100个共同种子对，换边后200局/候选；种子99000000–99000099。按胜率选取收益系数，持平时优先离原参数最近，再按配置id稳定排序。
2. **其他延时锦囊粗筛：1440局。** 在选定兵粮收益＋成本修正下，枚举g_indulgence=`[1.6,2.0,2.4]`、c_lightning=`[0.25,0.75,1.25]`的9种组合。各80个种子对；种子99100000–99100079。保留排名前三。
3. **独立验证：1280局。** 三个入围组合＋不修改乐/闪的combined对照，各160个种子对；种子99200000–99200159。同一排名原则选定extended，并写`frozen_selection.json`；允许选回“不扩展改动”的combined，而不是强迫选复杂版本。
4. **独立最终测试：5600局。** 7组，每组400个共同种子对、换边800局；种子99300000–99300399。前6组对固定规则，最后一组直接对原版：
   - fixed：纯固定规则自检。
   - original：原概率推断＋固定规则。
   - cost_only：只启用兵粮保留成本修正。
   - gain_only：只使用筛选出的兵粮收益系数。
   - combined：同时启用这两项。
   - extended：独立验证选定的乐/闪参数扩展版。
   - extended_vs_original：验证选定扩展版直接对原概率＋固定规则。

总计9320局。四阶段种子互不相交，也不使用之前诊断或复验种子；最终测试开始前就锁定选参。若同一参数被多个对照选中，保留重复配置并说明，不为了制造差异强行挑第二名。最终输出的部署参数也使用验证选择，不在看到测试成绩后改选。

这不是全局最优参数搜索；只对一个固定对手进行有限网格选参，可能对该对手过拟合。七组和多项配对差属于探索性比较，区间未做多重比较校正；对照不是等时预算。

## 保存与恢复

输出：`generated_data/delayed_fixed_tuning_20261221/`。

- `manifest.json`、`source_snapshot/`：规则、各预算、参数网格、种子分配、源码哈希和快照。
- 各阶段子目录内`design.json`：该阶段的冻结配置。
- 各阶段`pairs/<config>/<seed>.json`：逐换边种子对检查点，包含动作使用/拒绝次数、与固定规则建议的分歧和少量可见信息示例。
- 各阶段`summary.json`、`win_rates.png/.pdf`：中间或最终统计/图表。
- `supply_selection.json`、`validation_candidates.json`、`frozen_selection.json`：选参证据链。
- 根目录`summary.json`、`RESULTS.md`：最终独立测试；`selected_agent.json`：验证选定的可部署配置。
- `status.json`：阶段进度和错误；`audit.json`只在全程完成并核查数据覆盖与源码后产生。
- 同名前缀`.launch.json`、`.stdout.log`、`.stderr.log`：启动与运行日志。

主命令：

```powershell
python -B -m experiments.tuning.tune_delayed_fixed --out generated_data/delayed_fixed_tuning_20261221 --samples 64 --gain-pairs 100 --delayed-pairs 80 --validation-pairs 160 --test-pairs 400 --workers 4
```

中断后相同参数加`--resume`；源码与配置必须一致。进程锁阻止同目录重复运行。支持检查点恢复但不保证系统重启后自动启动。

使用导出的智能体：

```python
import json
from sgs2v2.agents.probability.tuned_fixed import DelayedScoreParams, TunedProbabilityFixedAgent
config = json.load(open('generated_data/delayed_fixed_tuning_20261221/selected_agent.json'))
agent = TunedProbabilityFixedAgent(DelayedScoreParams(**config['score_params']), samples=config['samples'], seed=1)
action = agent.choose_action(observation)
```

## 已执行的验证

- 14项新测试＋12项上轮诊断测试全部通过，覆盖数学式、默认新策略与旧版逐动作一致、机会成本边界、无观测修改、种子分区、选参持平规则、胜负方向和2×2对照。
- 端到端冒烟：100局，使用`--seed-offset 1000000`，与正式种子分离。四阶段、部署配置输出、最终统计和审计全部通过；不将冒烟胜率用于调参或结论。
- 相同冒烟配置加`--resume`成功，确认可复用检查点、选参一致且可重新生成报告。
- 正式流程已隐藏窗口启动，后续阶段自动衔接；没有申请权限、没有启动可见窗口，没有修改旧基线来制造优势。
## 正式启动后的检查

- 全量回归：`python -B -m unittest discover -s tests -q`，248项全部通过（约95秒，与正式任务并行）；I/O重试信息来自已有恢复测试。
- 已对照上轮源码哈希确认：引擎、实体牌规则、固定规则、原概率评分、原概率＋固定规则及上轮消融策略均保持不变。
- 正式主进程PID 72332；自动阶段已正常推进，stderr无错误。图表已用冒烟输出人工检查，正式结果会在各阶段完成时生成。
