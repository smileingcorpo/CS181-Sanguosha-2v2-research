# 2v2 三国杀智能体研究工作区

- [算法实现总览：三个规则版本、各变体及源代码位置](ALGORITHMS_README.md)


## 扩展规则 v0.2（2026-12-14）

本版一次增加决斗、南蛮入侵、万箭齐发、桃园结义、五谷丰登，共73张、14种牌。网页默认v0.2，也可选择原64张v0.1。Python的`Game(seed)`仍默认v0.1；扩展版使用`Game(seed, ruleset="v0.2")`。

- [扩展版完整玩家规则](docs/rules/EXPANDED_GAME_RULES_v0.2.md)
- [本批实现与验证记录](docs/experiments/CARD_EXPANSION_IMPLEMENTATION_20261214.md)
- [游戏引擎文件索引](docs/rules/GAME_ENGINE_CODE_INDEX.md)

启动界面：`python -B -m viewer.server`。

扩展版训练：在原MAPPO命令中添加`--ruleset v0.2`，使用新的空输出目录。新检查点的特征版本为2；旧MAPPO、旧VDMA检查点继续只用于v0.1。不要混合新旧规则比赛结果。

- [三国杀2v2简化版游戏规则（真人玩家版）](docs/rules/CURRENT_GAME_RULES.md)
- [游戏引擎代码索引](docs/rules/GAME_ENGINE_CODE_INDEX.md)
- [对局运行、智能体接入与评估代码索引](docs/experiments/RUNTIME_AND_EVALUATION_CODE_INDEX.md)

## 当前代码的功能分层

运行一场对局主要使用 `sgs2v2/`；其余目录分别服务于网页演示、研究实验、测试和文档，不必全部加载。

```text
sgs2v2/
  engine.py             游戏规则与状态转移
  agents/               按 probability、rollout、search、mappo 分目录
  inference/            持牌概率、历史已知牌、隐藏手牌采样
viewer/                 网页观战界面与本地服务
experiments/
  data/                 数据生成与数据审计
  calibration/          概率校准及预测准确性评估
  evaluation/           对局胜率、循环赛、消融与评分审计
  search/               搜索深度实验、局面测试及长任务续跑
  tuning/               评分参数调优与验证
  visualization/        读取实验结果并绘图
  training/             MAPPO 采集、训练、评测与多种子调度
tests/                  自动化回归测试，按下列功能分组
  engine/               引擎
  agents/               智能体
  inference/            概率与采样
  evaluation/           评测与统计工具
  data/                 数据审计
generated_data/         数据集、模型参数、评测结果与冻结源码
docs/                   规则、论文、实验记录、图表与演示材料
```

实验命令采用 `python -m experiments.<功能目录>.<模块名>`；例如 `python -m experiments.evaluation.agent_benchmark`。全部回归测试仍统一运行：`python -m unittest discover -s tests -v`。各入口详见[运行与评估代码索引](docs/experiments/RUNTIME_AND_EVALUATION_CODE_INDEX.md)。

`generated_data/` 中的隐藏真值审计标签仅供离线训练或评估，不得输入实战策略。

所有命令应从项目根目录运行，数据路径也相对于根目录解释。

## 为实现博弈算法，哪些是前置代码？

### 已具备的共用基础

1. **规则环境**：`sgs2v2.engine.Game` 管理回合、状态转移、合法动作、终局与胜负奖励。
2. **信息边界**：`Game.observe(seat)` 提供局部可见信息；`full_state()` 只用于调试/测试，不能传给实际决策策略。
3. **动作与回合接口**：一次 `step(action)` 后环境会自动处理强制结算，停在下一个真实决策点；这适合 rollout 和之后的树搜索。
4. **可重复与模拟支持**：环境支持种子、`clone()`、牌数守恒检查；用于复现实验和分支模拟。
5. **基准及验证**：有随机策略、冻结启发式策略、数据审计与自动化测试，方便做消融和配对评测。

### 各研究路线还需要的专属部分

| 路线 | 共用基础之外的关键准备 | 当前状态 |
|---|---|---|
| 概率推断 + 随机 rollout | 根据合法观测采样完整隐藏局面；固定后续策略；对候选动作重复模拟并平均终局回报 | 已有基础版 `BeliefRolloutAgent`，已有配对胜率评测入口，结果见基础版实验记录；仍需偏差审计 |
| 概率推断 + 对抗搜索 | 统一阵营效用；最大/最小节点；深度/剪枝/叶子评价；隐藏状态信念处理 | 已实现 `BeliefSearchAgent`：采样世界＋全宽限深阵营 minimax；深度与评估函数分开测试，固定深度实验已完成3200局；另有软时间预算实验 |
| 概率推断 + MCTS/ISMCTS | 信息集节点表示、节点统计量、选择/扩展/模拟/回传、合法动作处理和预算控制 | 尚未实现；当前采样器可复用 |
| PPO/MAPPO | 观测与候选动作编码、合法动作掩码、阵营轨迹、GAE/PPO、共享Actor、训练Critic、检查点 | 已实现顺序阵营决策版；全局/局部Critic各3个种子，正在训练 |

## 重要边界

概率校准器学习的是牌持有概率的映射，不是出牌策略；当前启发式参数是人工规则，不是通过强化学习训练所得。`BeliefRolloutAgent` 使用隐藏状态采样并随机模拟到终局，是简单确定化 rollout，不是 MCTS，也不能把它的结果说成树搜索效果。

## 主要入口

```powershell
# 全量测试
python -m unittest discover -s tests -v

# 一组配对胜率评估（工作量适中）
python -m experiments.evaluation.agent_benchmark --opponent balanced --games-per-side 100 --seed 50000

# 基础概率 + 随机 rollout 的配对胜率评测（每种对手100局）
python -m experiments.evaluation.benchmark_belief_rollout --samples 4 --games-per-side 50 --seed 870000 --out generated_data/belief_rollout_new_run.json

# 概率推断开关 × 评分参数的配对消融（600局）
python -m experiments.evaluation.ablate_probability_inference --games-per-side 50 --seed 910000 --out generated_data/probability_inference_ablation_new.json

# 概率推断信息来源分层对比（600局）
python -m experiments.evaluation.ablate_probability_evidence --games-per-side 50 --seed 920000 --out generated_data/probability_prior_evidence_new.json

# 运行概率 + rollout 智能体可在 Python 中导入
from sgs2v2.engine import Game
from sgs2v2.agents.rollout.agent import BeliefRolloutAgent
```



## 评分实验复核（2026-12-09）

- [对比方式、行动级诊断及统计解释](docs/experiments/SCORING_COMPARISON_AUDIT_20261209.md)
- [原900局评分消融实验](docs/experiments/SCORING_INFERENCE_ABLATION_LOG.md)

## 搜索树实验（2026-12-09）

- [算法、公式、分深度和评估函数实验日志](docs/experiments/BELIEF_SEARCH_DEPTH_EXPERIMENT_20261209.md)
- [后台实验实时进度](generated_data/search_tree_factorial_200games_20261210/STATUS.md)
- 算法入口：`sgs2v2.agents.search.agent.BeliefSearchAgent`，只接收当前玩家的可见观测。

## Git 保存范围

版本库保存源码、测试、规则与代码索引、实验说明、正式图表，以及 `generated_data/` 顶层的小型 JSON 报告和概率校准参数。原始 JSONL 数据、实验运行子目录（含逐局检查点和源码快照）、进程记录、日志与缓存通过 `.gitignore` 排除，仍保留在本机。仅克隆版本库不会恢复这些被忽略的原始数据与实验进度。

## 临时代码清理（2026-12-10）

本次删除了未接入实际智能体的早期演示链路 `sgs2v2/action_value.py`、`experiments/analyze_belief_state.py`，以及只验证这两个演示模块的 `tests/test_action_value.py`、`tests/test_integrated_analysis.py`；同时删除无关的 `examples/2048game.py`。这些文件可从 Git 初始提交 `952e409` 找回，历史实验记录中的相应介绍保留为当时的说明。

运行智能体、数据生成、概率校准、调参、胜率评测、正式绘图和必要的回归测试继续保留。一次性探测尽量直接在终端执行；确需写入文件的临时脚本用后删除，不混入核心库。进行中的搜索实验使用独立的冻结源码快照，本次未修改该快照及已有实验数据。

## 目录整理与旧实验复现（2026-12-10）

源码按功能移入子目录，算法和游戏规则未作调整。导入路径、源码哈希路径、测试及文档命令已同步更新；网页入口仍为 `python -B -m viewer.server`。

旧报告中的路径和源码哈希记录的是当时的版本，不随本次整理改写。续跑或严格重放旧实验时，须切换到对应的 `source_snapshot/` 冻结源码目录，使用其中的原始模块名；不能直接将新目录下的代码拼接到旧结果。已在冻结快照中运行的后台搜索不受本次移动影响。以下历史实验文档中的当前源码链接已更新，实际复现旧结果以冻结快照为准。
## 第 2、3、5 项研究（2026-12-11）

- [实现、配置、运行与验证日志](docs/experiments/RESEARCH_2_3_5_20261211.md)
- [智能体分目录说明](sgs2v2/agents/README.md)
- [MAPPO 训练进度](generated_data/mappo_research_20261211/STATUS.md)
- [固定评分概率推断实验](generated_data/research_2_3_20261211/probability/STATUS.md)
- [搜索时间预算实验](generated_data/research_2_3_20261211/search/STATUS.md)

算法实现的新导入路径参见上方说明；旧的 `sgs2v2.agents.heuristic_agent` 等平铺路径已移入对应子目录。当前游戏和原始基础策略不依赖 Torch；仅深度学习训练与部署需要 Torch，绘图使用 Matplotlib。
### 参考论文适配实验（2026-12-12）

新增的论文思路基线在 `sgs2v2/agents/paper_vdma/`，训练与接续队列在 `experiments/training/paper_vdma/`。它是SGS-VDMA的单调值分解核心适配和Recurrent AC消融，不是原论文完整复现。原文定位、适配差异、训练与比赛设计见 [实施记录](docs/experiments/PAPER_BASELINE_ADAPTATION_20261212.md)。正式任务等待当前MCTS实验完成后自动接续，运行产物与冻结源码统一放在 `generated_data/paper_baseline_20261212/`。
## v0.2基础方法对照（2026-12-15）

新增无需推断的固定优先级基线与独立随机基线；网页两侧都可以选择固定规则。四种主要方法（随机、固定规则、概率评分、采样对抗搜索）的循环赛，以及同一评分下的推断信息对照，见[实验说明与结果](docs/experiments/EXPANDED_BASELINES_20261215.md)。

实现分别位于`sgs2v2/agents/baselines/`、`probability/`和`search/`；统一比赛入口为`experiments/evaluation/expanded_baselines.py`。本轮没有训练模型或自动调参。

## 最终卡牌范围：v0.3（2026-12-19）

- 玩家规则：`docs/rules/三国杀2v2最终牌组规则_v0.3.md`。
- 固定牌表：`docs/rules/v0.3_card_manifest.json`，17种、79张；花色、点数和实体牌编号一并冻结。
- 新增判定区、乐不思蜀、兵粮寸断、闪电。自定义研究规则，不是官方全牌池；无懈可击、防具特效、属性伤害等简化边界写在规则第八节。
- 本次完成后不再新增卡牌；武将与技能另行规划。规则纠错应记录影响，不能将不同规则或不同牌表的比赛直接合并。
- `Game(seed=1, ruleset="v0.3")`显式启用；保留v0.1/v0.2，不静默迁移旧模型或旧实验。
- 实施与配对比赛记录：`docs/experiments/CARD_EXPANSION_V03_PLAN_20261219.md`。

### v0.3 基础算法对照（2026-12-19）

- 1600局、8组、每组100个配对种子，完成源码快照与结果审计；详见 [规则/牌表扩展记录](docs/experiments/CARD_EXPANSION_V03_PLAN_20261219.md)。
- [胜率矩阵图 PNG](generated_data/physical_round_robin_v03_20261219/analysis/round_robin_win_rates.png) / [PDF](generated_data/physical_round_robin_v03_20261219/analysis/round_robin_win_rates.pdf)。这是四人2v2团队对照，不是单人1v1。
- 固定规则、概率评分分别以98.5%击败随机；彼此为49%对51%，区间包含50%。深度1单样本搜索对固定/概率分别只有32%/23%，不能外推为搜索算法整体无效。

### v0.3 联合实体牌概率实验（2026-12-20）

- 初版用64个无放回实体牌样本联动手牌组合、救援、决斗及判定；200局审计通过。对固定规则44%（95%配对区间36%–52%），对旧概率评分58%（51%–65%）。这是探索性小样本；只能初步支持优于旧评分，未显示优于固定规则的证据。
- 在此基础上只增强群体锦囊（南蛮入侵、万箭齐发）评分，按同一后验手牌样本联合考虑响应牌和濒死救援桃；独立变体、旧策略保持不变。新增对照200局：对旧版实体牌概率53%（48%–58%），对固定规则51%（44%–58%），均未证明胜率优势。详见 [联合群体锦囊消融报告](docs/experiments/PHYSICAL_PROBABILITY_ENHANCEMENT_20261220.md) 和 [胜率图 PNG](generated_data/physical_probability_joint_aoe_v2_20261220/analysis/paired_win_rates.png) / [PDF](generated_data/physical_probability_joint_aoe_v2_20261220/analysis/paired_win_rates.pdf)。
- 新变体每次决策耗时约31毫秒，固定规则每次选择不到0.1毫秒量级；不属于等计算预算对比。联合推断没有训练模型，也不是全局对局搜索。
