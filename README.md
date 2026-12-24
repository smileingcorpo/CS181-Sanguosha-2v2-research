# 算法实现总览：三个规则版本与现存源代码

> 最新独立文档：[算法实现总览与历次测试胜率](ALGORITHMS_README.md)。
> 快速规则回归：`python -B -S -m unittest discover -s tests/engine -q`。训练、绘图和全部测试所需的依赖见 [requirements.txt](requirements.txt)；复查记录见[实现复查](docs/experiments/IMPLEMENTATION_FOLLOWUP.md)。


本文整理：**每个游戏规则版本实现过哪些算法变体？它们现在由哪些源代码文件实现？**

本文的“文件”指实现用的源代码，不是实验说明文档。所有链接相对于项目根目录，可直接点击查找。

## 阅读说明

- **规则版本**：v0.1、v0.2、v0.3，决定牌组与结算机制。
- **算法变体**：例如随机续局MCTS与规则续局MCTS，决策方式有所不同。
- **实验配置**：深度、预算、随机种子、训练时长等，通常不需要另一份算法代码。
- 同一份源码可以实现多种变体。下文注明是独立类，还是通过参数切换；不能按配置数量计算独立算法数量。
- “源码支持新规则”不代表“旧模型权重可以直接用于新规则”。学习模型需要规则匹配的编码和检查点。

| 规则版本 | 内容 | 引擎源码 |
| --- | --- | --- |
| v0.1 | 64张、9种牌型；简化2v2，保留距离、响应、救援 | [engine.py](sgs2v2/engine.py) |
| v0.2 | 73张、14种牌型；增加决斗、南蛮、万箭、桃园、五谷 | [expanded.py](sgs2v2/expanded.py)，复用基础引擎 |
| v0.3 | 79张、17种牌型；增加实体牌花色点数、乐不思蜀、兵粮寸断、闪电与判定 | [physical.py](sgs2v2/physical.py)，复用前两版 |

三版都是项目自定义研究规则，不是官方完整牌池；当前不含武将技能。

## 一、v0.1：简化规则下的算法实现

### 1. 概率推断系列

| 实现版本 | 做了什么 | 现存源代码 |
| --- | --- | --- |
| 基础持牌概率模型 | 从未知牌池和目标手牌数量计算持牌概率；最初只是模块，不会自己出牌 | [probability_inference.py](sgs2v2/inference/probability_inference.py)：`probability_at_least_one`、`estimate_hand_beliefs` |
| 加入确定的历史已知牌 | 追踪自己能够确认归属且仍有效的牌，再条件化推断 | [private_card_knowledge.py](sgs2v2/inference/private_card_knowledge.py)，配合上述概率模块 |
| 概率推断＋人工固定评分 | 给每个合法动作计算收益并排序，形成完整智能体 | [probability/agent.py](sgs2v2/agents/probability/agent.py)：`HeuristicAgent`、`AgentParams` |
| 不同信息量的对照 | 分别使用牌堆先验、当前公开状态、状态加历史，保持评分一致 | 同一文件中的`observe_beliefs`及`inference_mode`，不是三份独立源码 |
| 概率校准版 | 用数据修正持牌概率，再供评分使用；不是直接学习整套出牌策略 | [probability_inference.py](sgs2v2/inference/probability_inference.py)：`apply_platt`、`load_calibrator`；拟合入口见第五节 |
| 评分调参版 | 调整伤害、摸牌、拆牌和残血目标等权重 | 仍为`HeuristicAgent`＋`AgentParams`；调参在[experiments/tuning/tune_heuristic_agent.py](experiments/tuning/tune_heuristic_agent.py)等 |

`deck_prior`/`prior_only`仍使用概率，不等于纯固定规则。早期概率工具“v1—v7”包含采样、联合事件估计和数据审计等开发阶段，**不是七个完整智能体**。

### 2. 概率推断＋对抗搜索

| 实现版本 | 做了什么 | 现存源代码 |
| --- | --- | --- |
| 固定深度版 | 从合法观测采样隐藏世界，再做带alpha-beta剪枝的阵营minimax | [search/agent.py](sgs2v2/agents/search/agent.py)：`BeliefSearchAgent` |
| 软时间预算迭代加深版 | 从浅到深搜索，保留完成的深度；连第一层都未完成时使用明确记录的启发式回退 | [search/budgeted.py](sgs2v2/agents/search/budgeted.py)：`BudgetedBeliefSearchAgent` |
| 三种叶子评分 | 只看体力`hp_only`、综合资源`material`、加入战术因素`tactical` | [search/agent.py](sgs2v2/agents/search/agent.py)：`evaluate_state`，以`evaluator`切换 |

搜索深度、样本数和叶子评分做过对比，但不各自复制一套搜索源码。采样世界内的完全信息搜索是一种近似，不是严格的信息集最优求解。

### 3. 蒙特卡洛系列

| 实现版本 | 做了什么 | 现存源代码 |
| --- | --- | --- |
| 原始完整随机推演 | 每个候选动作采样隐藏局面，后续随机打到终局，另有安全上限处理 | [rollout/agent.py](sgs2v2/agents/rollout/agent.py)：`BeliefRolloutAgent` |
| 步数预算平坦MC | 在候选动作之间分配模拟，未终局则使用截断评分 | [rollout/budgeted.py](sgs2v2/agents/rollout/budgeted.py)：`BudgetedFlatRolloutAgent` |
| 规则续局平坦MC | 保留平坦模拟，改用启发式规则完成后续模拟 | [rollout/guided.py](sgs2v2/agents/rollout/guided.py)：`RuleGuidedFlatRolloutAgent` |
| 随机续局ISMCTS | 建树并用UCT分配模拟，按根玩家信息采样隐藏世界 | [mcts/agent.py](sgs2v2/agents/mcts/agent.py)：`InformationSetMCTSAgent` |
| 规则续局ISMCTS | 保留树上选择，改进树外续局 | [mcts/guided.py](sgs2v2/agents/mcts/guided.py)：`RuleGuidedInformationSetMCTSAgent` |
| 软时间预算版本 | 平坦MC/MCTS各配随机/规则续局，共四种组合；完成一次模拟后检查时间，允许超时 | [rollout/timed.py](sgs2v2/agents/rollout/timed.py)：四个`Timed...Agent`类 |

续局组件共用[rollout/continuation.py](sgs2v2/agents/rollout/continuation.py)，调用的是`HeuristicAgent(state_only)`启发式评分策略，**不是纯固定优先级的`FixedRuleAgent`**。公共采样、步数预算和模拟统计在[mcts/common.py](sgs2v2/agents/mcts/common.py)。本阶段做过相同步数与相同目标决策时间的比较。

### 4. 学习方法

| 实现版本 | 做了什么 | 现存源代码 |
| --- | --- | --- |
| 参数共享MAPPO | 共享Actor，各看各的观测；集中式Critic在训练时额外读取当前全场手牌 | [mappo/networks.py](sgs2v2/agents/mappo/networks.py)、[training/rollouts.py](experiments/training/rollouts.py)、[train_mappo.py](experiments/training/train_mappo.py) |
| 局部Critic共享PPO | 限制Critic只能使用当前行动者可见信息 | 同一训练入口的`critic_mode`配置；不是各人独立参数的IPPO |
| 论文启发VDMA适配版 | 共享GRU Actor，训练时使用单调价值分解 | [paper_vdma/networks.py](sgs2v2/agents/paper_vdma/networks.py)：`RecurrentActor`、`MonotonicCritic`；训练`mode=vdma_core` |
| 循环AC对照版 | 相同GRU Actor，Critic不做价值分解 | 同一网络文件的`CentralCritic`；训练`mode=recurrent_ac` |

MAPPO部署在[mappo/agent.py](sgs2v2/agents/mappo/agent.py)。论文路线的采集、更新、部署分别在[collector.py](experiments/training/paper_vdma/collector.py)、[train.py](experiments/training/paper_vdma/train.py)、[paper_vdma/agent.py](sgs2v2/agents/paper_vdma/agent.py)。上述路线已有训练与比赛记录；论文路线不是PPO，也不是作者完整系统的精确复现。

## 二、v0.2：扩展锦囊下的算法实现

### 1. 基础、概率、搜索和模拟

| 实现版本 | 现存源代码 | 本阶段变化 |
| --- | --- | --- |
| 随机基线 | [baselines/random.py](sgs2v2/agents/baselines/random.py)：`RandomAgent` | 随机选择合法动作 |
| 纯固定规则基线 | [baselines/fixed.py](sgs2v2/agents/baselines/fixed.py)：`FixedRuleAgent` | 按公开信息和人工优先级出牌，不计算隐藏持牌概率 |
| 概率推断＋固定评分 | [probability/agent.py](sgs2v2/agents/probability/agent.py) | 增加决斗、群攻、治疗和公开选牌评分；保留信息量对照 |
| 概率采样＋限深minimax | [search/agent.py](sgs2v2/agents/search/agent.py) | 适配新响应和结算节点，比较深度与评分 |
| 平坦MC／基础ISMCTS | [rollout/budgeted.py](sgs2v2/agents/rollout/budgeted.py)、[mcts/agent.py](sgs2v2/agents/mcts/agent.py) | 本阶段正式队列采用随机续局，比较模拟预算 |

原有完整随机推演及其他搜索模拟接口也做过兼容检查，但不能把兼容检查写成每个旧变体都完成了新版正式胜率实验。第三版的根先验优化也不应计入本阶段。

### 2. MAPPO系列：五种比较对象

| 实现版本 | 区别 | 现存源代码 |
| --- | --- | --- |
| 原始MAPPO | 随机初始化，集中式Critic，直接强化学习 | [train_mappo.py](experiments/training/train_mappo.py)、[rollouts.py](experiments/training/rollouts.py) |
| 局部Critic共享PPO | 只改变Critic信息范围 | 同一入口的`critic_mode` |
| 纯模仿模型 | 只学规则老师的动作，不继续强化学习 | [imitation_warmstart.py](experiments/training/imitation_warmstart.py) |
| 模仿初始化＋MAPPO | 先监督模仿，再PPO训练 | [run_imitation_study.py](experiments/training/run_imitation_study.py)调度模仿与`train_mappo.py` |
| 模仿初始化＋前期模仿约束＋MAPPO | PPO前期额外保留逐渐衰减的老师约束 | 同一组训练源码，以辅助损失配置切换 |

这些模型已有训练或相应评测记录。老师为概率推断规则智能体；与第三版的纯固定规则老师不同。部署都使用[MAPPOAgent](sgs2v2/agents/mappo/agent.py)，新版特征在[features_v2.py](sgs2v2/agents/mappo/features_v2.py)。

### 3. 论文启发路线：四种训练配置

| 配置名 | 内容 | 源代码及开关 |
| --- | --- | --- |
| `vdma_td1` | 值分解＋单步回报＋终局奖励 | [run_expanded_study.py](experiments/training/paper_vdma/run_expanded_study.py)中定义配置 |
| `vdma_td8` | 值分解＋最多8步回报＋终局奖励 | 同一配置文件，`mode=vdma_core`、`return_steps=8` |
| `ac_td8` | 无分解循环AC＋最多8步回报 | 同一配置文件，`mode=recurrent_ac` |
| `ac_td8_potential` | 循环AC＋最多8步回报＋势函数过程奖励 | 同一配置文件，`reward_mode=potential` |

四组共用[网络](sgs2v2/agents/paper_vdma/networks.py)、[采集和回报计算](experiments/training/paper_vdma/collector.py)、[训练更新](experiments/training/paper_vdma/train.py)，均完成过训练与比赛。过程奖励是工程适配，不是冒充论文未完整恢复的内在奖励机制。

## 三、v0.3：花色与判定下的算法实现

### 1. 概率推断系列

| 实现版本 | 主要区别 | 现存源代码 |
| --- | --- | --- |
| 原概率评分适配版 | 支持最终规则，延迟牌仍采用较简单的原评分 | [probability/agent.py](sgs2v2/agents/probability/agent.py)：`HeuristicAgent` |
| 联合实体牌概率版 | 联合考虑救援、决斗、花色点数和判定；群攻联合收益由`joint_aoe`切换 | [probability/physical_agent.py](sgs2v2/agents/probability/physical_agent.py)：`PhysicalProbabilityAgent`；推断在[physical_beliefs.py](sgs2v2/inference/physical_beliefs.py) |
| 概率推断＋固定规则混合版 | 固定规则安排基本顺序，概率评分调整目标和出牌门槛 | [probability/belief_fixed.py](sgs2v2/agents/probability/belief_fixed.py)：`BeliefGuidedFixedRuleAgent` |
| 混合方式拆分对照 | 只改目标、只控制出不出、二者结合，以及纯固定规则控制 | [probability/fixed_ablation.py](sgs2v2/agents/probability/fixed_ablation.py)：`ProbabilityFixedAblation`，以`mode`切换 |
| 延迟锦囊评分调参版 | 调整兵粮、乐不思蜀、闪电的收益/成本与溢出修正 | [probability/tuned_fixed.py](sgs2v2/agents/probability/tuned_fixed.py)：`DelayedScoreParams`、`TunedProbabilityFixedAgent` |
| 战术评分调参版 | 调整伤害、残血、群攻、决斗成本，并比较多参数组合 | [probability/tactical_tuned_fixed.py](sgs2v2/agents/probability/tactical_tuned_fixed.py)：`TacticalScoreParams`、`TacticalTunedFixedAgent` |
| 结构改进版 | 修正收益计算、开放候选、扩展溢出成本、尝试跨牌型排序 | [probability/structured_fixed.py](sgs2v2/agents/probability/structured_fixed.py)：`StructuralParams`、`StructuredProbabilityFixedAgent` |

结构版的开关为`corrected`、`open_candidates`、`overflow`、`joint_order`，组合复用同一类。上述路线有对应比赛或消融记录。这里的采样用来计算概率，不因此变成MCTS；评分参数经比赛选择，也不等于概率公式自己学会了最优策略。

### 2. 概率推断＋对抗搜索

- 仍由[search/agent.py](sgs2v2/agents/search/agent.py)中的`BeliefSearchAgent`实现，复用实体牌隐藏世界重建。
- 做过深度1—5、追加5/6/7以及复验，不为每个深度建立独立文件。
- 相关执行与配置在[expanded_search_study.py](experiments/evaluation/expanded_search_study.py)。本阶段深度实验主要用`material`评分，不能说完整重做了第一版三评分全交叉实验。
- 深度按实际决策节点计数，包括响应、弃牌，不是完整玩家回合。

### 3. 学习方法

| 实现版本 | 区别 | 现存源代码 |
| --- | --- | --- |
| 基础MAPPO | 最终规则编码＋共享Actor＋集中式Critic | [features_v3.py](sgs2v2/agents/mappo/features_v3.py)、[networks.py](sgs2v2/agents/mappo/networks.py)、[train_mappo.py](experiments/training/train_mappo.py) |
| 论文启发VDMA多步版 | GRU Actor、价值分解、多步回报，适配第三版特征 | [paper_vdma/networks.py](sgs2v2/agents/paper_vdma/networks.py)、[collector.py](experiments/training/paper_vdma/collector.py)、[train.py](experiments/training/paper_vdma/train.py) |
| 延长训练MAPPO | 原方法增加训练节点预算 | 同一`train_mappo.py`；配置在[run_v03_improvement.py](experiments/training/run_v03_improvement.py) |
| 纯模仿模型 | 以未修改的纯固定规则为老师，只监督训练Actor | [warmstart_v03.py](experiments/training/warmstart_v03.py) |
| 模仿增强MAPPO | 模仿初始化＋衰减模仿约束，打包调整学习率、熵及有选择节点的Actor损失归一化 | [warmstart_v03.py](experiments/training/warmstart_v03.py)、[train_mappo.py](experiments/training/train_mappo.py)、[run_v03_improvement.py](experiments/training/run_v03_improvement.py) |

上述学习路线已有训练与比赛记录。MAPPO和VDMA的多种子复验入口为[run_v03_multiseed_study.py](experiments/training/run_v03_multiseed_study.py)；多种子不是新算法。增强MAPPO不只是延长训练，也不能把变化全部归因于其中某一个改动。

### 4. 当前MCTS优化：四种预设配置

配置由[v03_mcts_optimization.py](experiments/evaluation/v03_mcts_optimization.py)构造，算法本体仍在智能体目录。

| 配置名 | 方法 | 算法源码及参数 |
| --- | --- | --- |
| `random_material` | 随机续局＋基础资源评分 | [mcts/agent.py](sgs2v2/agents/mcts/agent.py)：`InformationSetMCTSAgent`，`evaluator=material`，无根先验 |
| `rule_material` | 启发式规则续局＋基础评分 | [mcts/guided.py](sgs2v2/agents/mcts/guided.py)：`RuleGuidedInformationSetMCTSAgent` |
| `prior_rule_material` | 规则续局＋根节点动作先验＋基础评分 | 同一规则续局类，`root_prior_strength=1.0`；先验和选择项在[mcts/agent.py](sgs2v2/agents/mcts/agent.py)的`root_action_priors`、`select_edge` |
| `rule_tactical` | 规则续局＋战术叶子评分 | 同一规则续局类，`evaluator=tactical`；最终调用[search/agent.py](sgs2v2/agents/search/agent.py)中的`evaluate_state` |

这是四种配置，不是所有因素组合的完整全因子实验。1024/4096/16384指模拟引擎步数预算，不是树深度或完整模拟局数。完成状态应读取`generated_data/v03_mcts_optimization_formal_20261222/status.json`，不在本文固定运行中进度。

## 四、现存算法源文件完整索引

下表覆盖`sgs2v2/agents/`当前所有非`__init__.py`的Python文件，路径前缀为`sgs2v2/agents/`。

| 文件 | 主要类或作用 |
| --- | --- |
| [baselines/random.py](sgs2v2/agents/baselines/random.py) | `RandomAgent`：随机基线 |
| [baselines/fixed.py](sgs2v2/agents/baselines/fixed.py) | `FixedRuleAgent`：纯固定规则 |
| [probability/agent.py](sgs2v2/agents/probability/agent.py) | `HeuristicAgent`、`AgentParams`：基础概率与评分 |
| [probability/physical_agent.py](sgs2v2/agents/probability/physical_agent.py) | `PhysicalProbabilityAgent`：联合实体牌概率评分 |
| [probability/belief_fixed.py](sgs2v2/agents/probability/belief_fixed.py) | `BeliefGuidedFixedRuleAgent`：概率＋固定规则 |
| [probability/fixed_ablation.py](sgs2v2/agents/probability/fixed_ablation.py) | `ProbabilityFixedAblation`：混合方式消融 |
| [probability/tuned_fixed.py](sgs2v2/agents/probability/tuned_fixed.py) | `DelayedScoreParams`、`TunableDelayedScorer`、`TunedProbabilityFixedAgent` |
| [probability/tactical_tuned_fixed.py](sgs2v2/agents/probability/tactical_tuned_fixed.py) | `TacticalScoreParams`、`TacticalTunableScorer`、`TacticalTunedFixedAgent` |
| [probability/structured_fixed.py](sgs2v2/agents/probability/structured_fixed.py) | `StructuralParams`、`StructuredProbabilityFixedAgent` |
| [search/agent.py](sgs2v2/agents/search/agent.py) | `BeliefSearchAgent`、`evaluate_state`、`complete_observation` |
| [search/budgeted.py](sgs2v2/agents/search/budgeted.py) | `BudgetedBeliefSearchAgent`：软预算迭代加深 |
| [rollout/agent.py](sgs2v2/agents/rollout/agent.py) | `BeliefRolloutAgent`：原始随机完整推演 |
| [rollout/budgeted.py](sgs2v2/agents/rollout/budgeted.py) | `BudgetedFlatRolloutAgent`：步数预算平坦MC |
| [rollout/continuation.py](sgs2v2/agents/rollout/continuation.py) | `RuleContinuationMixin`：MC/MCTS共用的启发式续局组件 |
| [rollout/guided.py](sgs2v2/agents/rollout/guided.py) | `RuleGuidedFlatRolloutAgent`：规则续局平坦MC |
| [rollout/timed.py](sgs2v2/agents/rollout/timed.py) | `SoftTimeBudgetBase`及四个时间预算类：`TimedFlatRolloutAgent`、`TimedInformationSetMCTSAgent`、`TimedRuleGuidedFlatRolloutAgent`、`TimedRuleGuidedInformationSetMCTSAgent` |
| [mcts/agent.py](sgs2v2/agents/mcts/agent.py) | `InformationSetMCTSAgent`、`Node`、`Edge`，UCT和可选根先验 |
| [mcts/common.py](sgs2v2/agents/mcts/common.py) | `PosteriorWorlds`、`SimulationAgentBase`、`SimulationStats`及截断评分 |
| [mcts/guided.py](sgs2v2/agents/mcts/guided.py) | `RuleGuidedInformationSetMCTSAgent`：规则续局ISMCTS |
| [mappo/agent.py](sgs2v2/agents/mappo/agent.py) | `MAPPOAgent`：仅Actor部署 |
| [mappo/networks.py](sgs2v2/agents/mappo/networks.py) | `Actor`、`Critic`和候选动作分布 |
| [mappo/features.py](sgs2v2/agents/mappo/features.py) | v0.1编码以及按规则/特征版本选择编码器 |
| [mappo/features_v2.py](sgs2v2/agents/mappo/features_v2.py) | v0.2观测、动作、Critic编码 |
| [mappo/features_v3.py](sgs2v2/agents/mappo/features_v3.py) | v0.3实体牌、花色和判定等编码 |
| [paper_vdma/agent.py](sgs2v2/agents/paper_vdma/agent.py) | `PaperVDMAAgent`：循环Actor部署，座位记忆隔离 |
| [paper_vdma/networks.py](sgs2v2/agents/paper_vdma/networks.py) | `RecurrentActor`、`MonotonicCritic`、`CentralCritic` |

`__init__.py`用于包初始化或导出，不另算一种算法。网络、编码、公共采样和续局组件也不是单独的出牌智能体。原始`BeliefRolloutAgent`使用历史接口`choose_action(game, viewer)`；其他常用智能体主要使用`choose_action(obs)`，接入时应查看对应接口。

### 共用推断源码

| 文件 | 用途 |
| --- | --- |
| [probability_inference.py](sgs2v2/inference/probability_inference.py) | 超几何概率、校准、带已知牌条件的持牌估计 |
| [private_card_knowledge.py](sgs2v2/inference/private_card_knowledge.py) | 从合法可见历史追踪已知牌 |
| [belief_sampling.py](sgs2v2/inference/belief_sampling.py) | `sample_hidden_hands`、`estimate_event_probability`，隐藏手牌采样与联合事件估计 |
| [physical_beliefs.py](sgs2v2/inference/physical_beliefs.py) | `sample_physical_beliefs`、`PhysicalBeliefSummary`，实体牌联合样本与统计 |

## 五、训练、调参和比赛的主要源码入口

智能体文件负责选动作；以下文件负责产生参数、训练模型或比较策略，不要把两者混淆。

| 任务 | 源代码入口 |
| --- | --- |
| 概率校准 | [fit_probability_calibrator.py](experiments/calibration/fit_probability_calibrator.py)、[fit_probability_calibrator_v2.py](experiments/calibration/fit_probability_calibrator_v2.py)、[evaluate_all_card_beliefs.py](experiments/calibration/evaluate_all_card_beliefs.py) |
| 早期评分调参 | [tune_heuristic_agent.py](experiments/tuning/tune_heuristic_agent.py)、[tune_threat_bonus.py](experiments/tuning/tune_threat_bonus.py)、[validate_tuned_agent.py](experiments/tuning/validate_tuned_agent.py)、[validate_threat_bonus.py](experiments/tuning/validate_threat_bonus.py) |
| 信息量和评分消融 | [ablate_probability_evidence.py](experiments/evaluation/ablate_probability_evidence.py)、[ablate_probability_inference.py](experiments/evaluation/ablate_probability_inference.py)、[ablate_scoring_inference.py](experiments/evaluation/ablate_scoring_inference.py) |
| 搜索深度和评分比较 | [benchmark_search_depth.py](experiments/search/benchmark_search_depth.py)、[expanded_search_study.py](experiments/evaluation/expanded_search_study.py) |
| MC/MCTS预算、续局和耗时 | [monte_carlo_budget.py](experiments/evaluation/monte_carlo_budget.py)、[run_monte_carlo_study.py](experiments/evaluation/run_monte_carlo_study.py)、[expanded_mcts_study.py](experiments/evaluation/expanded_mcts_study.py) |
| MAPPO采集、更新、多种子调度 | [rollouts.py](experiments/training/rollouts.py)、[train_mappo.py](experiments/training/train_mappo.py)、[run_suite.py](experiments/training/run_suite.py) |
| v0.2模仿与强化学习 | [imitation_warmstart.py](experiments/training/imitation_warmstart.py)、[run_imitation_study.py](experiments/training/run_imitation_study.py) |
| 论文方法训练与实验 | [collector.py](experiments/training/paper_vdma/collector.py)、[train.py](experiments/training/paper_vdma/train.py)、[run_study.py](experiments/training/paper_vdma/run_study.py)、[run_expanded_study.py](experiments/training/paper_vdma/run_expanded_study.py) |
| v0.3联合概率和混合诊断 | [physical_probability_study.py](experiments/evaluation/physical_probability_study.py)、[probability_fixed_diagnosis.py](experiments/evaluation/probability_fixed_diagnosis.py) |
| v0.3评分调参与组合 | [tune_delayed_fixed.py](experiments/tuning/tune_delayed_fixed.py)、[screen_tactical_fixed.py](experiments/tuning/screen_tactical_fixed.py)、[combine_tactical_fixed.py](experiments/tuning/combine_tactical_fixed.py) |
| v0.3结构改进实验 | [structural_probability_study.py](experiments/evaluation/structural_probability_study.py) |
| v0.3学习方法比较与多种子复验 | [v03_learning_benchmark.py](experiments/evaluation/v03_learning_benchmark.py)、[run_v03_multiseed_study.py](experiments/training/run_v03_multiseed_study.py)、[v03_multiseed_benchmark.py](experiments/evaluation/v03_multiseed_benchmark.py) |
| v0.3长训练和模仿增强 | [warmstart_v03.py](experiments/training/warmstart_v03.py)、[run_v03_improvement.py](experiments/training/run_v03_improvement.py) |
| v0.3四配置MCTS优化 | [v03_mcts_optimization.py](experiments/evaluation/v03_mcts_optimization.py) |
| 通用比赛和巡回赛 | [matched_runner.py](experiments/evaluation/matched_runner.py)、[agent_tournament.py](experiments/evaluation/agent_tournament.py)、[expanded_baselines.py](experiments/evaluation/expanded_baselines.py) |

训练得到的模型、选出的参数、逐局结果和冻结源码快照在`generated_data/`对应实验目录中，不在算法`.py`里。重现旧实验应使用其记录的配置、检查点和冻结源码，不直接用当前源码替换。

## 六、历史文件与使用边界

- `sgs2v2/heuristic_agent.py`、`belief_search_agent.py`、`belief_rollout_agent.py`等旧路径已重构到上述目录，不要继续按旧路径查找。
- 早期独立演示`action_value.py`、`analyze_belief_state.py`已删除，不能列为当前可直接运行的算法；相关概率、采样、智能体功能仍在现存模块中。
- 不把随机、纯固定规则、固定先验概率评分混成同一种基线；不把概率校准、评分调参、模仿学习、强化学习混成同一种训练。
- 本清单没有将DQN或表格Q-learning列为已经完成的独立训练路线。
- 实战Actor只能读取合法观测；集中式Critic使用隐藏信息仅限训练，不得作为Actor实战输入。

## 七、历次测试胜率汇总

按三个**规则版本**整理主要已完成的对局测试，数字从现存JSON汇总和逐模型结果核对。历史长表可展开查看，最新MCTS结果直接展示。

### 7.1 先看统计口径

- **胜率＝胜局／总局数；得分率＝（胜局＋0.5×平局）／总局数。** 两者不混称，只有得分率的历史记录不改标为胜率。
- 每行均为左侧候选方的成绩；`A vs B`记录A的胜率。有平局时，不能用`1−A胜率`作为B胜率。所有正式对战仍是四人2v2，不是单角色1v1。
- 大多数实验以共同牌局种子交换阵营。不同规则、批次、对手、预算和检查点的结果分开报告，不合并成总体排名。
- `balanced`是默认概率推断＋人工评分，`aggressive`／`defensive`是其评分参数变体，**不是**后来的纯固定规则`fixed`。`prior`／`prior_fixed`仍使用先验概率。
- 第一版`belief_fixed`是当时的概率＋固定评分；第三版同名配置可能指概率辅助纯固定规则的混合策略，需结合本批配置识别。
- `flat`为平坦蒙特卡洛，`ismcts`为信息集MCTS；`search`／`minimax`为采样世界对抗搜索。早期MC实验的`rule`是冻结启发式概率评分对手，不是第三版纯固定规则；规则续局也调用启发式评分策略。
- `final`为最后检查点，`selected`为仅按独立验证集选择的检查点，不是按测试胜率挑模型。配置保留原名，便于对应源码和参数文件。
- 第三版混合诊断中，`target_only`只改变目标，`gate_only`只决定是否出牌，`combined`同时改变两者；调参批次的`original`是旧混合版，`anchor`是该批起点，不是所有实验统一不变的参数。
- 区间照录原汇总；合计多个训练种子但没有现成合并区间时填“—”，不简单平均各模型区间。区间可能是配对或交叉bootstrap，未做多重比较校正，点估计高不等于可靠领先。
- 相同模拟步数不等于相同时间，相同训练节点数不等于相同优化次数或耗时。100%不是未来必胜；同策略换边自对弈50%只用于流程检查。
- 除明确标注的小样本和验证集外，优先展示最终正式测试。筛选集最高分、Brier概率误差、模仿一致率和代码测试通过率不当作胜率。

### 7.2 v0.1：简化规则


<details>
<summary>A1．早期概率评分智能体与随机／不同评分风格</summary>

来源：[agent_benchmark_random_500.json](generated_data/agent_benchmark_random_500.json)；[agent_benchmark_balanced_150.json](generated_data/agent_benchmark_balanced_150.json)；[agent_benchmark_aggressive_150.json](generated_data/agent_benchmark_aggressive_150.json)；[agent_benchmark_defensive_150.json](generated_data/agent_benchmark_defensive_150.json)。
此批只保留得分率，区间也是得分率区间，不擅自写成胜率。

| 候选方 | 对手 | 局数 | 得分率 | 得分率95%区间 |
| --- | --- | --- | --- | --- |
| 原始概率＋评分 | random | 1000 | 99.60% | 99.20%～99.90% |
| 原始概率＋评分 | balanced | 300 | 50.00% | 50.00%～50.00% |
| 原始概率＋评分 | aggressive | 300 | 53.00% | 50.67%～55.33% |
| 原始概率＋评分 | defensive | 300 | 51.00% | 47.67%～54.33% |

</details>


<details>
<summary>A2．早期评分、威胁参数和概率校准：独立验证／控制</summary>

来源：[heuristic_tuning_validation.json](generated_data/heuristic_tuning_validation.json)；[threat_bonus_validation.json](generated_data/threat_bonus_validation.json)；[threat_bonus_validation_wide.json](generated_data/threat_bonus_validation_wide.json)；[calibration_policy_ablation.json](generated_data/calibration_policy_ablation.json)。
本表是验证或控制实验，不冒充后来统一盲测；旧文件仅记录得分率。

| 批次 | 策略 | 对手 | 局数 | 得分率 |
| --- | --- | --- | --- | --- |
| 评分验证 | baseline | random | 200 | 100.00% |
| 评分验证 | baseline | weak | 200 | 98.50% |
| 评分验证 | baseline | balanced | 200 | 52.00% |
| 评分验证 | baseline | aggressive | 200 | 50.50% |
| 评分验证 | baseline | defensive | 200 | 51.50% |
| 评分验证 | mixed_safe | random | 200 | 100.00% |
| 评分验证 | mixed_safe | weak | 200 | 98.25% |
| 评分验证 | mixed_safe | balanced | 200 | 50.50% |
| 评分验证 | mixed_safe | aggressive | 200 | 50.00% |
| 评分验证 | mixed_safe | defensive | 200 | 51.50% |
| threat_bonus_validation | no_threat_bonus | balanced | 200 | 50.00% |
| threat_bonus_validation | tuned_0.25 | balanced | 200 | 50.00% |
| threat_bonus_validation | no_threat_bonus | aggressive | 200 | 49.50% |
| threat_bonus_validation | tuned_0.25 | aggressive | 200 | 49.50% |
| threat_bonus_validation | no_threat_bonus | defensive | 200 | 51.50% |
| threat_bonus_validation | tuned_0.25 | defensive | 200 | 51.50% |
| threat_bonus_validation_wide | no_threat_bonus | balanced | 200 | 50.50% |
| threat_bonus_validation_wide | tuned_3 | balanced | 200 | 51.00% |
| threat_bonus_validation_wide | no_threat_bonus | aggressive | 200 | 52.00% |
| threat_bonus_validation_wide | tuned_3 | aggressive | 200 | 52.50% |
| threat_bonus_validation_wide | no_threat_bonus | defensive | 200 | 54.00% |
| threat_bonus_validation_wide | tuned_3 | defensive | 200 | 54.50% |
| 校准控制 | raw_score | balanced | 300 | 49.67% |
| 校准控制 | calibrated_score | balanced | 300 | 50.00% |
| 校准控制 | raw_score | aggressive | 300 | 54.67% |
| 校准控制 | calibrated_score | aggressive | 300 | 53.67% |
| 校准控制 | raw_score | defensive | 300 | 50.00% |
| 校准控制 | calibrated_score | defensive | 300 | 52.33% |

</details>


<details>
<summary>A3．六种早期策略循环赛：4500局</summary>

来源：[round_robin_longrun.json](generated_data/round_robin_longrun.json)。
weak是历史弱规则参照，不是后来的FixedRuleAgent。胜率从原始胜局计算；原区间仅针对得分率，不移作胜率区间。

| 候选方 → 对手／配置 | 局数 | 胜／平／负 | 胜率 | 得分率 | 胜率95%区间 |
| --- | --- | --- | --- | --- | --- |
| random → weak | 300 | 207／77／16 | 69.00% | 81.83% | — |
| random → balanced | 300 | 1／1／298 | 0.33% | 0.50% | — |
| random → aggressive | 300 | 2／0／298 | 0.67% | 0.67% | — |
| random → defensive | 300 | 0／1／299 | 0.00% | 0.17% | — |
| random → calibrated | 300 | 1／0／299 | 0.33% | 0.33% | — |
| weak → balanced | 300 | 3／3／294 | 1.00% | 1.50% | — |
| weak → aggressive | 300 | 3／6／291 | 1.00% | 2.00% | — |
| weak → defensive | 300 | 4／5／291 | 1.33% | 2.17% | — |
| weak → calibrated | 300 | 2／4／294 | 0.67% | 1.33% | — |
| balanced → aggressive | 300 | 156／0／144 | 52.00% | 52.00% | — |
| balanced → defensive | 300 | 151／0／149 | 50.33% | 50.33% | — |
| balanced → calibrated | 300 | 152／0／148 | 50.67% | 50.67% | — |
| aggressive → defensive | 300 | 141／0／159 | 47.00% | 47.00% | — |
| aggressive → calibrated | 300 | 146／0／154 | 48.67% | 48.67% | — |
| defensive → calibrated | 300 | 150／0／150 | 50.00% | 50.00% | — |

</details>


<details>
<summary>A4．概率推断信息与评分参数2×2对照：600局</summary>

来源：[probability_inference_ablation_20261208.json](generated_data/probability_inference_ablation_20261208.json)。
固定先验仍使用概率，不能解释为完全不用概率。

| 候选方 → 对手／配置 | 局数 | 胜／平／负 | 胜率 | 得分率 | 胜率95%区间 |
| --- | --- | --- | --- | --- | --- |
| default_prior_only_vs_default_full | 100 | 51／0／49 | 51.00% | 51.00% | — |
| default_prior_only_vs_mixed_fast_prior_only | 100 | 51／0／49 | 51.00% | 51.00% | — |
| default_prior_only_vs_mixed_fast_full | 100 | 49／0／51 | 49.00% | 49.00% | — |
| default_full_vs_mixed_fast_prior_only | 100 | 51／0／49 | 51.00% | 51.00% | — |
| default_full_vs_mixed_fast_full | 100 | 49／0／51 | 49.00% | 49.00% | — |
| mixed_fast_prior_only_vs_mixed_fast_full | 100 | 48／0／52 | 48.00% | 48.00% | — |

</details>


<details>
<summary>A5．牌堆先验／当前状态／状态＋历史：600局</summary>

来源：[probability_prior_evidence_experiment_20261208.json](generated_data/probability_prior_evidence_experiment_20261208.json)。
固定先验仍使用概率，不能解释为完全不用概率。

| 候选方 → 对手／配置 | 局数 | 胜／平／负 | 胜率 | 得分率 | 胜率95%区间 |
| --- | --- | --- | --- | --- | --- |
| deck_prior_vs_state_only | 100 | 49／0／51 | 49.00% | 49.00% | — |
| deck_prior_vs_history_plus_state | 100 | 52／0／48 | 52.00% | 52.00% | — |
| state_only_vs_history_plus_state | 100 | 51／0／49 | 51.00% | 51.00% | — |
| deck_prior_vs_random | 100 | 100／0／0 | 100.00% | 100.00% | — |
| state_only_vs_random | 100 | 100／0／0 | 100.00% | 100.00% | — |
| history_plus_state_vs_random | 100 | 100／0／0 | 100.00% | 100.00% | — |

</details>


<details>
<summary>A6．评分方式与推断信息交叉：900局</summary>

来源：[scoring_inference_ablation_20261208.json](generated_data/scoring_inference_ablation_20261208.json)。
固定先验仍使用概率，不能解释为完全不用概率。

| 候选方 → 对手／配置 | 局数 | 胜／平／负 | 胜率 | 得分率 | 胜率95%区间 |
| --- | --- | --- | --- | --- | --- |
| deck_prior_standard_vs_state_only_standard | 100 | 49／0／51 | 49.00% | 49.00% | — |
| deck_prior_standard_vs_history_plus_state_standard | 100 | 48／0／52 | 48.00% | 48.00% | — |
| state_only_standard_vs_history_plus_state_standard | 100 | 49／0／51 | 49.00% | 49.00% | — |
| deck_prior_threat_emphasis_vs_state_only_threat_emphasis | 100 | 49／0／51 | 49.00% | 49.00% | — |
| deck_prior_threat_emphasis_vs_history_plus_state_threat_emphasis | 100 | 48／0／52 | 48.00% | 48.00% | — |
| state_only_threat_emphasis_vs_history_plus_state_threat_emphasis | 100 | 49／0／51 | 49.00% | 49.00% | — |
| deck_prior_standard_vs_deck_prior_threat_emphasis | 100 | 50／0／50 | 50.00% | 50.00% | — |
| state_only_standard_vs_state_only_threat_emphasis | 100 | 50／0／50 | 50.00% | 50.00% | — |
| history_plus_state_standard_vs_history_plus_state_threat_emphasis | 100 | 50／0／50 | 50.00% | 50.00% | — |

</details>


<details>
<summary>A7．最初完整随机推演：每对手20局</summary>

来源：[belief_rollout_vs_random_20261208.json](generated_data/belief_rollout_vs_random_20261208.json)；[belief_rollout_vs_balanced_20261208.json](generated_data/belief_rollout_vs_balanced_20261208.json)。
探索性小样本，不能证明稳定强弱；冻结规则对手实为当时的balanced概率评分。

| 候选方 → 对手／配置 | 局数 | 胜／平／负 | 胜率 | 得分率 | 胜率95%区间 |
| --- | --- | --- | --- | --- | --- |
| 完整随机推演 → random | 20 | 19／0／1 | 95.00% | 95.00% | 85.00%～100.00% |
| 完整随机推演 → balanced | 20 | 4／0／16 | 20.00% | 20.00% | 5.00%～35.00% |

</details>


<details>
<summary>A8．8小时搜索实验：每配置306局共同子集</summary>

来源：[search_tree_longrun_20261209/aligned_summary.json](generated_data/search_tree_longrun_20261209/aligned_summary.json)。
按153个完整换边种子对对齐；不计未对齐尾部。对手是冻结默认启发式概率评分策略。

| 候选方 → 对手／配置 | 局数 | 胜／平／负 | 胜率 | 得分率 | 胜率95%区间 |
| --- | --- | --- | --- | --- | --- |
| heuristic_control | 306 | 153／0／153 | 50.00% | 50.00% | 50.00%～50.00% |
| d1_material | 306 | 77／1／228 | 25.16% | 25.33% | 20.92%～29.08% |
| d2_material | 306 | 131／0／175 | 42.81% | 42.81% | 37.25%～48.04% |
| d3_material | 306 | 149／0／157 | 48.69% | 48.69% | 44.12%～53.27% |
| d4_material | 306 | 187／0／119 | 61.11% | 61.11% | 56.21%～66.01% |
| d5_material | 306 | 198／0／108 | 64.71% | 64.71% | 59.80%～69.61% |
| d3_hp_only | 306 | 160／0／146 | 52.29% | 52.29% | 47.39%～57.19% |
| d3_tactical | 306 | 160／0／146 | 52.29% | 52.29% | 47.71%～56.86% |

</details>


<details>
<summary>A9．搜索深度1—5 × 三种评分：3200局</summary>

来源：[search_tree_factorial_200games_20261210/combined_summary.json](generated_data/search_tree_factorial_200games_20261210/combined_summary.json)。
每配置200局，含同策略控制；与前批使用不同种子，不能当作同批增量。

| 候选方 → 对手／配置 | 局数 | 胜／平／负 | 胜率 | 得分率 | 胜率95%区间 |
| --- | --- | --- | --- | --- | --- |
| heuristic_control | 200 | 100／0／100 | 50.00% | 50.00% | 50.00%～50.00% |
| d1_hp_only | 200 | 80／0／120 | 40.00% | 40.00% | 35.00%～45.00% |
| d1_material | 200 | 46／1／153 | 23.00% | 23.25% | 17.50%～28.00% |
| d1_tactical | 200 | 41／1／158 | 20.50% | 20.75% | 15.00%～26.00% |
| d2_hp_only | 200 | 93／0／107 | 46.50% | 46.50% | 40.00%～53.00% |
| d2_material | 200 | 80／0／120 | 40.00% | 40.00% | 34.00%～45.50% |
| d2_tactical | 200 | 82／0／118 | 41.00% | 41.00% | 35.50%～46.50% |
| d3_hp_only | 200 | 103／0／97 | 51.50% | 51.50% | 46.00%～57.50% |
| d3_material | 200 | 95／0／105 | 47.50% | 47.50% | 41.50%～54.00% |
| d3_tactical | 200 | 102／0／98 | 51.00% | 51.00% | 45.00%～56.50% |
| d4_hp_only | 200 | 109／0／91 | 54.50% | 54.50% | 48.50%～60.00% |
| d4_material | 200 | 122／0／78 | 61.00% | 61.00% | 55.00%～67.00% |
| d4_tactical | 200 | 120／0／80 | 60.00% | 60.00% | 54.50%～66.00% |
| d5_hp_only | 200 | 132／0／68 | 66.00% | 66.00% | 60.50%～71.50% |
| d5_material | 200 | 131／0／69 | 65.50% | 65.50% | 59.50%～71.50% |
| d5_tactical | 200 | 120／0／80 | 60.00% | 60.00% | 54.50%～65.50% |

</details>


<details>
<summary>A10．概率信息模式＋历史敏感评分复验：3600局</summary>

来源：[research_2_3_20261211/probability/summary.json](generated_data/research_2_3_20261211/probability/summary.json)。
original为原评分，history_sensitive为历史敏感评分配置，不是所有组都只改信息。

| 候选方 → 对手／配置 | 局数 | 胜／平／负 | 胜率 | 得分率 | 胜率95%区间 |
| --- | --- | --- | --- | --- | --- |
| history_sensitive/deck_prior vs aggressive | 200 | 96／0／104 | 48.00% | 48.00% | 44.00%～52.00% |
| history_sensitive/deck_prior vs balanced | 200 | 98／0／102 | 49.00% | 49.00% | 45.50%～52.50% |
| history_sensitive/deck_prior vs random | 200 | 199／0／1 | 99.50% | 99.50% | 98.50%～100.00% |
| history_sensitive/history_plus_state vs aggressive | 200 | 101／0／99 | 50.50% | 50.50% | 47.00%～54.00% |
| history_sensitive/history_plus_state vs balanced | 200 | 101／0／99 | 50.50% | 50.50% | 49.00%～52.50% |
| history_sensitive/history_plus_state vs random | 200 | 200／0／0 | 100.00% | 100.00% | 100.00%～100.00% |
| history_sensitive/state_only vs aggressive | 200 | 100／0／100 | 50.00% | 50.00% | 45.50%～54.50% |
| history_sensitive/state_only vs balanced | 200 | 96／0／104 | 48.00% | 48.00% | 45.00%～51.00% |
| history_sensitive/state_only vs random | 200 | 200／0／0 | 100.00% | 100.00% | 100.00%～100.00% |
| original/deck_prior vs aggressive | 200 | 96／0／104 | 48.00% | 48.00% | 44.00%～52.00% |
| original/deck_prior vs balanced | 200 | 98／0／102 | 49.00% | 49.00% | 45.50%～52.50% |
| original/deck_prior vs random | 200 | 199／0／1 | 99.50% | 99.50% | 98.50%～100.00% |
| original/history_plus_state vs aggressive | 200 | 103／0／97 | 51.50% | 51.50% | 48.00%～55.00% |
| original/history_plus_state vs balanced | 200 | 100／0／100 | 50.00% | 50.00% | 50.00%～50.00% |
| original/history_plus_state vs random | 200 | 200／0／0 | 100.00% | 100.00% | 100.00%～100.00% |
| original/state_only vs aggressive | 200 | 100／0／100 | 50.00% | 50.00% | 45.50%～54.50% |
| original/state_only vs balanced | 200 | 96／0／104 | 48.00% | 48.00% | 44.50%～51.00% |
| original/state_only vs random | 200 | 200／0／0 | 100.00% | 100.00% | 100.00%～100.00% |

</details>


<details>
<summary>A11．软时间预算搜索：1800局</summary>

来源：[research_2_3_20261211/search/summary.json](generated_data/research_2_3_20261211/search/summary.json)。
预算可超时，第一层未完成时可能启发式回退。

| 候选方 → 对手／配置 | 局数 | 胜／平／负 | 胜率 | 得分率 | 胜率95%区间 |
| --- | --- | --- | --- | --- | --- |
| hp_only/0.03s vs aggressive | 100 | 40／0／60 | 40.00% | 40.00% | 33.00%～47.00% |
| hp_only/0.03s vs balanced | 100 | 40／0／60 | 40.00% | 40.00% | 34.00%～46.00% |
| hp_only/0.1s vs aggressive | 100 | 35／0／65 | 35.00% | 35.00% | 28.00%～42.00% |
| hp_only/0.1s vs balanced | 100 | 31／0／69 | 31.00% | 31.00% | 23.00%～38.00% |
| hp_only/0.3s vs aggressive | 100 | 41／0／59 | 41.00% | 41.00% | 33.00%～49.00% |
| hp_only/0.3s vs balanced | 100 | 39／0／61 | 39.00% | 39.00% | 31.00%～47.00% |
| material/0.03s vs aggressive | 100 | 33／0／67 | 33.00% | 33.00% | 26.00%～40.00% |
| material/0.03s vs balanced | 100 | 31／1／68 | 31.00% | 31.50% | 23.00%～39.00% |
| material/0.1s vs aggressive | 100 | 34／0／66 | 34.00% | 34.00% | 26.00%～43.00% |
| material/0.1s vs balanced | 100 | 34／0／66 | 34.00% | 34.00% | 27.00%～41.00% |
| material/0.3s vs aggressive | 100 | 45／0／55 | 45.00% | 45.00% | 36.00%～55.00% |
| material/0.3s vs balanced | 100 | 44／0／56 | 44.00% | 44.00% | 34.00%～54.00% |
| tactical/0.03s vs aggressive | 100 | 26／0／74 | 26.00% | 26.00% | 19.00%～33.00% |
| tactical/0.03s vs balanced | 100 | 21／0／79 | 21.00% | 21.00% | 14.00%～28.00% |
| tactical/0.1s vs aggressive | 100 | 42／0／58 | 42.00% | 42.00% | 34.00%～50.00% |
| tactical/0.1s vs balanced | 100 | 38／0／62 | 38.00% | 38.00% | 30.00%～46.00% |
| tactical/0.3s vs aggressive | 100 | 45／0／55 | 45.00% | 45.00% | 37.00%～53.00% |
| tactical/0.3s vs balanced | 100 | 46／0／54 | 46.00% | 46.00% | 38.00%～54.00% |

</details>


<details>
<summary>A12．搜索采样数1追加对照：600局</summary>

来源：[research_2_3_20261211/search_samples1/summary.json](generated_data/research_2_3_20261211/search_samples1/summary.json)。
与采样8的追加配置共同检查采样数和软时间预算的影响。

| 候选方 → 对手／配置 | 局数 | 胜／平／负 | 胜率 | 得分率 | 胜率95%区间 |
| --- | --- | --- | --- | --- | --- |
| hp_only/0.1s vs aggressive | 100 | 46／0／54 | 46.00% | 46.00% | 40.00%～52.00% |
| hp_only/0.1s vs balanced | 100 | 42／0／58 | 42.00% | 42.00% | 35.00%～49.00% |
| material/0.1s vs aggressive | 100 | 38／0／62 | 38.00% | 38.00% | 30.00%～46.00% |
| material/0.1s vs balanced | 100 | 37／0／63 | 37.00% | 37.00% | 30.00%～44.00% |
| tactical/0.1s vs aggressive | 100 | 37／0／63 | 37.00% | 37.00% | 28.00%～46.00% |
| tactical/0.1s vs balanced | 100 | 26／0／74 | 26.00% | 26.00% | 18.00%～35.00% |

</details>


<details>
<summary>A13．搜索采样数8追加对照：600局</summary>

来源：[research_2_3_20261211/search_samples8/summary.json](generated_data/research_2_3_20261211/search_samples8/summary.json)。
增加采样占用同一时间预算，可能降低完成的搜索深度。

| 候选方 → 对手／配置 | 局数 | 胜／平／负 | 胜率 | 得分率 | 胜率95%区间 |
| --- | --- | --- | --- | --- | --- |
| hp_only/0.1s vs aggressive | 100 | 39／0／61 | 39.00% | 39.00% | 32.00%～46.00% |
| hp_only/0.1s vs balanced | 100 | 33／0／67 | 33.00% | 33.00% | 26.00%～40.00% |
| material/0.1s vs aggressive | 100 | 30／0／70 | 30.00% | 30.00% | 23.00%～37.00% |
| material/0.1s vs balanced | 100 | 29／0／71 | 29.00% | 29.00% | 22.00%～36.00% |
| tactical/0.1s vs aggressive | 100 | 26／0／74 | 26.00% | 26.00% | 19.00%～33.00% |
| tactical/0.1s vs balanced | 100 | 27／0／73 | 27.00% | 27.00% | 20.00%～34.00% |

</details>


<details>
<summary>A14．第一版MAPPO／局部Critic共享PPO：最终模型</summary>

来源：[mappo_research_20261211/centralized_seed11/final_evaluation.json](generated_data/mappo_research_20261211/centralized_seed11/final_evaluation.json)；[mappo_research_20261211/centralized_seed22/final_evaluation.json](generated_data/mappo_research_20261211/centralized_seed22/final_evaluation.json)；[mappo_research_20261211/centralized_seed33/final_evaluation.json](generated_data/mappo_research_20261211/centralized_seed33/final_evaluation.json)；[mappo_research_20261211/local_seed11/final_evaluation.json](generated_data/mappo_research_20261211/local_seed11/final_evaluation.json)；[mappo_research_20261211/local_seed22/final_evaluation.json](generated_data/mappo_research_20261211/local_seed22/final_evaluation.json)；[mappo_research_20261211/local_seed33/final_evaluation.json](generated_data/mappo_research_20261211/local_seed33/final_evaluation.json)。
每模型约100万训练决策；每对手每模型200局，3训练种子合计600局。 合计胜局，不挑最好的种子，不重新构造跨种子区间。

| 候选方 → 对手／配置 | 局数 | 胜／平／负 | 胜率 | 得分率 | 胜率95%区间 |
| --- | --- | --- | --- | --- | --- |
| centralized → balanced | 600 | 447／0／153 | 74.50% | 74.50% | — |
| centralized → random | 600 | 600／0／0 | 100.00% | 100.00% | — |
| centralized → aggressive | 600 | 458／1／141 | 76.33% | 76.42% | — |
| local → balanced | 600 | 452／0／148 | 75.33% | 75.33% | — |
| local → random | 600 | 600／0／0 | 100.00% | 100.00% | — |
| local → aggressive | 600 | 458／0／142 | 76.33% | 76.33% | — |

</details>


<details>
<summary>A15．MAPPO不同训练长度：检查点共同测试</summary>

来源：[mappo_checkpoint_comparison_20261211/summary.json](generated_data/mappo_checkpoint_comparison_20261211/summary.json)。
每格3训练种子，每模型500局，合计1500局；对手balanced。测试种子不同于A14，最终模型百分数变化不等于模型被改动。

| Critic | 每模型训练节点 | 训练种子 | 局数 | 平均胜率 | 原合并95%区间 |
| --- | --- | --- | --- | --- | --- |
| centralized | 100352 | 3 | 1500 | 59.40% | 52.20%～66.40% |
| centralized | 200704 | 3 | 1500 | 70.00% | 66.27%～73.27% |
| centralized | 400384 | 3 | 1500 | 70.27% | 66.87%～73.27% |
| centralized | 600064 | 3 | 1500 | 71.13% | 68.00%～74.27% |
| centralized | 1000448 | 3 | 1500 | 71.40% | 67.93%～74.53% |
| local | 100352 | 3 | 1500 | 62.13% | 55.60%～68.00% |
| local | 200704 | 3 | 1500 | 69.60% | 66.33%～72.80% |
| local | 400384 | 3 | 1500 | 70.60% | 67.20%～73.80% |
| local | 600064 | 3 | 1500 | 70.93% | 67.60%～74.20% |
| local | 1000448 | 3 | 1500 | 71.40% | 68.33%～74.40% |

</details>


<details>
<summary>A16．七类策略两两循环赛：7560局</summary>

来源：[agent_tournament_20261212/results/summary.json](generated_data/agent_tournament_20261212/results/summary.json)。
每对阵360局，学习模型均衡轮换；取最终results，不使用旧恢复目录的running汇总。belief_fixed是第一版概率评分。

| 候选方 → 对手／配置 | 局数 | 胜／平／负 | 胜率 | 得分率 | 胜率95%区间 |
| --- | --- | --- | --- | --- | --- |
| belief_fixed vs mappo_global | 360 | 83／1／276 | 23.06% | 23.19% | 19.44%～26.94% |
| belief_fixed vs ppo_local | 360 | 80／0／280 | 22.22% | 22.22% | 18.61%～26.11% |
| belief_fixed vs rollout4 | 360 | 280／1／79 | 77.78% | 77.92% | 73.61%～81.94% |
| belief_fixed vs search_d2 | 360 | 215／0／145 | 59.72% | 59.72% | 55.28%～64.44% |
| mappo_global vs ppo_local | 360 | 171／1／188 | 47.50% | 47.64% | 43.61%～51.39% |
| prior_fixed vs belief_fixed | 360 | 178／0／182 | 49.44% | 49.44% | 47.50%～51.39% |
| prior_fixed vs mappo_global | 360 | 80／0／280 | 22.22% | 22.22% | 18.33%～26.11% |
| prior_fixed vs ppo_local | 360 | 82／0／278 | 22.78% | 22.78% | 18.89%～26.39% |
| prior_fixed vs rollout4 | 360 | 287／1／72 | 79.72% | 79.86% | 75.83%～83.61% |
| prior_fixed vs search_d2 | 360 | 200／0／160 | 55.56% | 55.56% | 51.11%～60.28% |
| random vs belief_fixed | 360 | 2／0／358 | 0.56% | 0.56% | 0.00%～1.39% |
| random vs mappo_global | 360 | 0／0／360 | 0.00% | 0.00% | 0.00%～0.00% |
| random vs ppo_local | 360 | 0／0／360 | 0.00% | 0.00% | 0.00%～0.00% |
| random vs prior_fixed | 360 | 1／0／359 | 0.28% | 0.28% | 0.00%～0.83% |
| random vs rollout4 | 360 | 2／0／358 | 0.56% | 0.56% | 0.00%～1.39% |
| random vs search_d2 | 360 | 0／0／360 | 0.00% | 0.00% | 0.00%～0.00% |
| rollout4 vs mappo_global | 360 | 18／0／342 | 5.00% | 5.00% | 3.06%～7.22% |
| rollout4 vs ppo_local | 360 | 22／0／338 | 6.11% | 6.11% | 3.89%～8.61% |
| rollout4 vs search_d2 | 360 | 61／0／299 | 16.94% | 16.94% | 13.33%～20.56% |
| search_d2 vs mappo_global | 360 | 96／1／263 | 26.67% | 26.81% | 22.50%～30.83% |
| search_d2 vs ppo_local | 360 | 97／0／263 | 26.94% | 26.94% | 22.78%～31.11% |

</details>


<details>
<summary>A17．平坦MC／ISMCTS步数预算对照：9720局</summary>

来源：[monte_carlo_study_20261212/main/summary.json](generated_data/monte_carlo_study_20261212/main/summary.json)。
固定模拟引擎步数，不保证相同时间。

| 候选方 → 对手／配置 | 局数 | 胜／平／负 | 胜率 | 得分率 | 胜率95%区间 |
| --- | --- | --- | --- | --- | --- |
| flat/1024 vs mappo | 540 | 12／0／528 | 2.22% | 2.22% | 1.11%～3.52% |
| flat/1024 vs minimax | 540 | 28／0／512 | 5.19% | 5.19% | 3.33%～7.04% |
| flat/1024 vs rule | 540 | 31／0／509 | 5.74% | 5.74% | 3.89%～7.96% |
| flat/16384 vs mappo | 540 | 158／0／382 | 29.26% | 29.26% | 25.93%～32.78% |
| flat/16384 vs minimax | 540 | 269／0／271 | 49.81% | 49.81% | 45.74%～53.89% |
| flat/16384 vs rule | 540 | 284／0／256 | 52.59% | 52.59% | 48.70%～56.30% |
| flat/4096 vs mappo | 540 | 35／0／505 | 6.48% | 6.48% | 4.63%～8.52% |
| flat/4096 vs minimax | 540 | 88／1／451 | 16.30% | 16.39% | 13.15%～19.26% |
| flat/4096 vs rule | 540 | 114／1／425 | 21.11% | 21.20% | 17.96%～24.26% |
| ismcts/1024 vs mappo | 540 | 11／0／529 | 2.04% | 2.04% | 0.93%～3.33% |
| ismcts/1024 vs minimax | 540 | 30／0／510 | 5.56% | 5.56% | 3.70%～7.41% |
| ismcts/1024 vs rule | 540 | 43／1／496 | 7.96% | 8.06% | 5.74%～10.19% |
| ismcts/16384 vs mappo | 540 | 165／0／375 | 30.56% | 30.56% | 27.04%～33.89% |
| ismcts/16384 vs minimax | 540 | 277／1／262 | 51.30% | 51.39% | 47.04%～55.37% |
| ismcts/16384 vs rule | 540 | 285／0／255 | 52.78% | 52.78% | 48.70%～56.85% |
| ismcts/4096 vs mappo | 540 | 44／0／496 | 8.15% | 8.15% | 5.93%～10.56% |
| ismcts/4096 vs minimax | 540 | 110／0／430 | 20.37% | 20.37% | 17.04%～23.52% |
| ismcts/4096 vs rule | 540 | 130／0／410 | 24.07% | 24.07% | 20.56%～27.59% |

</details>


<details>
<summary>A18．随机续局／启发式规则续局：2592局</summary>

来源：[monte_carlo_continuation_20261214/main/summary.json](generated_data/monte_carlo_continuation_20261214/main/summary.json)。
只比较预设预算和冻结对手；规则续局调用启发式概率评分。

| 候选方 → 对手／配置 | 局数 | 胜／平／负 | 胜率 | 得分率 | 胜率95%区间 |
| --- | --- | --- | --- | --- | --- |
| flat/random/1024 vs mappo | 108 | 2／0／106 | 1.85% | 1.85% | 0.00%～4.63% |
| flat/random/1024 vs minimax | 108 | 5／0／103 | 4.63% | 4.63% | 0.93%～9.26% |
| flat/random/1024 vs rule | 108 | 13／0／95 | 12.04% | 12.04% | 5.56%～19.44% |
| flat/random/4096 vs mappo | 108 | 5／0／103 | 4.63% | 4.63% | 0.93%～8.33% |
| flat/random/4096 vs minimax | 108 | 23／0／85 | 21.30% | 21.30% | 13.89%～28.70% |
| flat/random/4096 vs rule | 108 | 29／0／79 | 26.85% | 26.85% | 19.44%～34.26% |
| flat/rule/1024 vs mappo | 108 | 6／0／102 | 5.56% | 5.56% | 1.85%～10.19% |
| flat/rule/1024 vs minimax | 108 | 12／0／96 | 11.11% | 11.11% | 5.56%～16.67% |
| flat/rule/1024 vs rule | 108 | 19／0／89 | 17.59% | 17.59% | 12.04%～24.07% |
| flat/rule/4096 vs mappo | 108 | 11／0／97 | 10.19% | 10.19% | 5.56%～15.74% |
| flat/rule/4096 vs minimax | 108 | 37／0／71 | 34.26% | 34.26% | 25.93%～42.59% |
| flat/rule/4096 vs rule | 108 | 36／1／71 | 33.33% | 33.80% | 25.93%～41.67% |
| ismcts/random/1024 vs mappo | 108 | 1／0／107 | 0.93% | 0.93% | 0.00%～2.78% |
| ismcts/random/1024 vs minimax | 108 | 11／0／97 | 10.19% | 10.19% | 5.56%～15.74% |
| ismcts/random/1024 vs rule | 108 | 7／0／101 | 6.48% | 6.48% | 2.78%～11.11% |
| ismcts/random/4096 vs mappo | 108 | 9／0／99 | 8.33% | 8.33% | 3.70%～12.96% |
| ismcts/random/4096 vs minimax | 108 | 22／0／86 | 20.37% | 20.37% | 12.96%～27.78% |
| ismcts/random/4096 vs rule | 108 | 24／1／83 | 22.22% | 22.69% | 14.81%～29.63% |
| ismcts/rule/1024 vs mappo | 108 | 6／0／102 | 5.56% | 5.56% | 1.85%～10.19% |
| ismcts/rule/1024 vs minimax | 108 | 21／0／87 | 19.44% | 19.44% | 12.96%～25.93% |
| ismcts/rule/1024 vs rule | 108 | 21／0／87 | 19.44% | 19.44% | 12.04%～26.85% |
| ismcts/rule/4096 vs mappo | 108 | 17／0／91 | 15.74% | 15.74% | 9.26%～23.15% |
| ismcts/rule/4096 vs minimax | 108 | 35／0／73 | 32.41% | 32.41% | 24.07%～40.74% |
| ismcts/rule/4096 vs rule | 108 | 39／0／69 | 36.11% | 36.11% | 27.78%～44.44% |

</details>


<details>
<summary>A19．相同目标决策时间MC／ISMCTS：4212局</summary>

来源：[monte_carlo_wallclock_20261214/main/summary.json](generated_data/monte_carlo_wallclock_20261214/main/summary.json)。
0.25／0.5／1秒是软目标；state_rule是不搜索的启发式参照。

| 候选方 → 对手／配置 | 局数 | 胜／平／负 | 胜率 | 得分率 | 胜率95%区间 |
| --- | --- | --- | --- | --- | --- |
| flat_random/0.25s vs mappo | 108 | 3／0／105 | 2.78% | 2.78% | 0.00%～6.48% |
| flat_random/0.25s vs minimax | 108 | 8／0／100 | 7.41% | 7.41% | 2.78%～12.04% |
| flat_random/0.25s vs rule | 108 | 11／0／97 | 10.19% | 10.19% | 4.63%～16.67% |
| flat_random/0.5s vs mappo | 108 | 7／0／101 | 6.48% | 6.48% | 1.85%～12.04% |
| flat_random/0.5s vs minimax | 108 | 20／0／88 | 18.52% | 18.52% | 12.04%～25.00% |
| flat_random/0.5s vs rule | 108 | 26／0／82 | 24.07% | 24.07% | 15.74%～32.41% |
| flat_random/1s vs mappo | 108 | 13／0／95 | 12.04% | 12.04% | 6.48%～17.59% |
| flat_random/1s vs minimax | 108 | 38／0／70 | 35.19% | 35.19% | 25.93%～44.44% |
| flat_random/1s vs rule | 108 | 39／1／68 | 36.11% | 36.57% | 27.78%～44.44% |
| flat_rule/0.25s vs mappo | 108 | 4／0／104 | 3.70% | 3.70% | 0.93%～7.41% |
| flat_rule/0.25s vs minimax | 108 | 19／0／89 | 17.59% | 17.59% | 11.11%～24.07% |
| flat_rule/0.25s vs rule | 108 | 18／0／90 | 16.67% | 16.67% | 10.19%～23.15% |
| flat_rule/0.5s vs mappo | 108 | 7／0／101 | 6.48% | 6.48% | 2.78%～11.11% |
| flat_rule/0.5s vs minimax | 108 | 29／0／79 | 26.85% | 26.85% | 19.44%～34.26% |
| flat_rule/0.5s vs rule | 108 | 25／0／83 | 23.15% | 23.15% | 15.74%～31.48% |
| flat_rule/1s vs mappo | 108 | 17／0／91 | 15.74% | 15.74% | 9.26%～22.22% |
| flat_rule/1s vs minimax | 108 | 26／0／82 | 24.07% | 24.07% | 16.67%～31.48% |
| flat_rule/1s vs rule | 108 | 36／1／71 | 33.33% | 33.80% | 25.00%～40.74% |
| ismcts_random/0.25s vs mappo | 108 | 2／0／106 | 1.85% | 1.85% | 0.00%～4.63% |
| ismcts_random/0.25s vs minimax | 108 | 9／0／99 | 8.33% | 8.33% | 2.78%～13.89% |
| ismcts_random/0.25s vs rule | 108 | 12／0／96 | 11.11% | 11.11% | 5.56%～16.67% |
| ismcts_random/0.5s vs mappo | 108 | 5／0／103 | 4.63% | 4.63% | 0.93%～8.33% |
| ismcts_random/0.5s vs minimax | 108 | 16／0／92 | 14.81% | 14.81% | 9.26%～21.30% |
| ismcts_random/0.5s vs rule | 108 | 24／0／84 | 22.22% | 22.22% | 15.74%～28.70% |
| ismcts_random/1s vs mappo | 108 | 24／0／84 | 22.22% | 22.22% | 14.81%～30.56% |
| ismcts_random/1s vs minimax | 108 | 41／0／67 | 37.96% | 37.96% | 29.63%～47.22% |
| ismcts_random/1s vs rule | 108 | 37／0／71 | 34.26% | 34.26% | 26.85%～41.67% |
| ismcts_rule/0.25s vs mappo | 108 | 8／0／100 | 7.41% | 7.41% | 2.78%～12.04% |
| ismcts_rule/0.25s vs minimax | 108 | 16／0／92 | 14.81% | 14.81% | 8.33%～21.30% |
| ismcts_rule/0.25s vs rule | 108 | 30／0／78 | 27.78% | 27.78% | 20.37%～36.11% |
| ismcts_rule/0.5s vs mappo | 108 | 8／0／100 | 7.41% | 7.41% | 2.78%～12.04% |
| ismcts_rule/0.5s vs minimax | 108 | 27／0／81 | 25.00% | 25.00% | 16.67%～33.33% |
| ismcts_rule/0.5s vs rule | 108 | 29／0／79 | 26.85% | 26.85% | 19.44%～34.26% |
| ismcts_rule/1s vs mappo | 108 | 23／0／85 | 21.30% | 21.30% | 13.89%～29.63% |
| ismcts_rule/1s vs minimax | 108 | 41／0／67 | 37.96% | 37.96% | 29.63%～46.30% |
| ismcts_rule/1s vs rule | 108 | 41／0／67 | 37.96% | 37.96% | 29.63%～46.30% |
| state_rule vs mappo | 108 | 28／0／80 | 25.93% | 25.93% | 19.44%～32.41% |
| state_rule vs minimax | 108 | 63／0／45 | 58.33% | 58.33% | 49.07%～67.59% |
| state_rule vs rule | 108 | 52／0／56 | 48.15% | 48.15% | 45.37%～50.00% |

</details>


<details>
<summary>A20．论文启发VDMA与循环AC：7128局</summary>

来源：[paper_baseline_20261212/evaluation/summary.json](generated_data/paper_baseline_20261212/evaluation/summary.json)。
跨训练种子和对手模型组合合计胜局，未重算跨种子区间。

| 候选方 → 对手／配置 | 局数 | 胜／平／负 | 胜率 | 得分率 | 胜率95%区间 |
| --- | --- | --- | --- | --- | --- |
| recurrent_ac → belief_fixed | 648 | 329／1／318 | 50.77% | 50.85% | — |
| recurrent_ac → mappo_global | 648 | 139／3／506 | 21.45% | 21.68% | — |
| recurrent_ac → ppo_local | 648 | 139／1／508 | 21.45% | 21.53% | — |
| recurrent_ac → rollout4 | 648 | 482／3／163 | 74.38% | 74.61% | — |
| recurrent_ac → search_d2 | 648 | 304／0／344 | 46.91% | 46.91% | — |
| vdma_core → belief_fixed | 648 | 434／0／214 | 66.98% | 66.98% | — |
| vdma_core → mappo_global | 648 | 281／6／361 | 43.36% | 43.83% | — |
| vdma_core → ppo_local | 648 | 301／1／346 | 46.45% | 46.53% | — |
| vdma_core → recurrent_ac | 648 | 479／0／169 | 73.92% | 73.92% | — |
| vdma_core → rollout4 | 648 | 597／0／51 | 92.13% | 92.13% | — |
| vdma_core → search_d2 | 648 | 467／0／181 | 72.07% | 72.07% | — |

</details>

### 7.3 v0.2：扩展锦囊


<details>
<summary>B1．基础策略与先验控制：800局</summary>

来源：[expanded_baselines_20261215/main/summary.json](generated_data/expanded_baselines_20261215/main/summary.json)。
每格100局，搜索为深度2、采样2；main_fixed_probability记录固定规则方的成绩，注意方向。

| 候选方 → 对手／配置 | 局数 | 胜／平／负 | 胜率 | 得分率 | 胜率95%区间 |
| --- | --- | --- | --- | --- | --- |
| main_random_fixed | 100 | 0／0／100 | 0.00% | 0.00% | 0.00%～0.00% |
| main_random_probability | 100 | 1／0／99 | 1.00% | 1.00% | 0.00%～3.00% |
| main_random_search | 100 | 0／0／100 | 0.00% | 0.00% | 0.00%～0.00% |
| main_fixed_probability | 100 | 44／0／56 | 44.00% | 44.00% | 35.00%～54.00% |
| main_fixed_search | 100 | 65／0／35 | 65.00% | 65.00% | 57.00%～73.00% |
| main_probability_search | 100 | 62／0／38 | 62.00% | 62.00% | 52.00%～72.00% |
| control_prior_probability | 100 | 50／0／50 | 50.00% | 50.00% | 46.00%～54.00% |
| control_prior_fixed | 100 | 57／0／43 | 57.00% | 57.00% | 49.00%～65.00% |

</details>


<details>
<summary>B2．搜索深度和评分交叉实验：4800局</summary>

来源：[expanded_long_tasks_20261215/search/summary.json](generated_data/expanded_long_tasks_20261215/search/summary.json)。
每格200局，配置名包含评分、深度和对手。

| 候选方 → 对手／配置 | 局数 | 胜／平／负 | 胜率 | 得分率 | 胜率95%区间 |
| --- | --- | --- | --- | --- | --- |
| hp_only_d1_vs_fixed | 200 | 76／0／124 | 38.00% | 38.00% | 31.50%～44.00% |
| hp_only_d1_vs_probability | 200 | 63／0／137 | 31.50% | 31.50% | 26.00%～37.50% |
| hp_only_d2_vs_fixed | 200 | 89／0／111 | 44.50% | 44.50% | 38.00%～50.50% |
| hp_only_d2_vs_probability | 200 | 74／0／126 | 37.00% | 37.00% | 31.50%～42.00% |
| hp_only_d3_vs_fixed | 200 | 73／0／127 | 36.50% | 36.50% | 30.00%～42.50% |
| hp_only_d3_vs_probability | 200 | 79／0／121 | 39.50% | 39.50% | 34.00%～45.00% |
| hp_only_d4_vs_fixed | 200 | 87／0／113 | 43.50% | 43.50% | 37.00%～50.00% |
| hp_only_d4_vs_probability | 200 | 91／0／109 | 45.50% | 45.50% | 40.00%～51.00% |
| material_d1_vs_fixed | 200 | 47／0／153 | 23.50% | 23.50% | 18.00%～29.00% |
| material_d1_vs_probability | 200 | 51／0／149 | 25.50% | 25.50% | 19.50%～31.50% |
| material_d2_vs_fixed | 200 | 77／0／123 | 38.50% | 38.50% | 32.50%～44.50% |
| material_d2_vs_probability | 200 | 70／0／130 | 35.00% | 35.00% | 29.00%～41.50% |
| material_d3_vs_fixed | 200 | 92／0／108 | 46.00% | 46.00% | 39.50%～52.00% |
| material_d3_vs_probability | 200 | 91／0／109 | 45.50% | 45.50% | 39.00%～52.00% |
| material_d4_vs_fixed | 200 | 101／0／99 | 50.50% | 50.50% | 44.00%～56.50% |
| material_d4_vs_probability | 200 | 98／0／102 | 49.00% | 49.00% | 42.50%～55.00% |
| tactical_d1_vs_fixed | 200 | 29／0／171 | 14.50% | 14.50% | 10.00%～19.00% |
| tactical_d1_vs_probability | 200 | 25／0／175 | 12.50% | 12.50% | 8.00%～17.00% |
| tactical_d2_vs_fixed | 200 | 65／0／135 | 32.50% | 32.50% | 27.00%～38.00% |
| tactical_d2_vs_probability | 200 | 64／0／136 | 32.00% | 32.00% | 26.50%～37.50% |
| tactical_d3_vs_fixed | 200 | 79／0／121 | 39.50% | 39.50% | 34.00%～45.00% |
| tactical_d3_vs_probability | 200 | 75／0／125 | 37.50% | 37.50% | 31.50%～43.50% |
| tactical_d4_vs_fixed | 200 | 87／0／113 | 43.50% | 43.50% | 37.00%～50.00% |
| tactical_d4_vs_probability | 200 | 85／0／115 | 42.50% | 42.50% | 36.50%～49.00% |

</details>


<details>
<summary>B3．扩展版MAPPO／局部Critic：原始最终模型</summary>

来源：[expanded_long_tasks_20261215/training/centralized_seed11/final_evaluation.json](generated_data/expanded_long_tasks_20261215/training/centralized_seed11/final_evaluation.json)；[expanded_long_tasks_20261215/training/centralized_seed22/final_evaluation.json](generated_data/expanded_long_tasks_20261215/training/centralized_seed22/final_evaluation.json)；[expanded_long_tasks_20261215/training/centralized_seed33/final_evaluation.json](generated_data/expanded_long_tasks_20261215/training/centralized_seed33/final_evaluation.json)；[expanded_long_tasks_20261215/training/local_seed11/final_evaluation.json](generated_data/expanded_long_tasks_20261215/training/local_seed11/final_evaluation.json)；[expanded_long_tasks_20261215/training/local_seed22/final_evaluation.json](generated_data/expanded_long_tasks_20261215/training/local_seed22/final_evaluation.json)；[expanded_long_tasks_20261215/training/local_seed33/final_evaluation.json](generated_data/expanded_long_tasks_20261215/training/local_seed33/final_evaluation.json)。
每模型约200万训练决策；每对手每模型500局，3训练种子合计1500局。不同于后续共同盲测。

| 候选方 → 对手／配置 | 局数 | 胜／平／负 | 胜率 | 得分率 | 胜率95%区间 |
| --- | --- | --- | --- | --- | --- |
| centralized → balanced | 1500 | 791／0／709 | 52.73% | 52.73% | — |
| centralized → random | 1500 | 1499／0／1 | 99.93% | 99.93% | — |
| centralized → aggressive | 1500 | 819／0／681 | 54.60% | 54.60% | — |
| local → balanced | 1500 | 777／0／723 | 51.80% | 51.80% | — |
| local → random | 1500 | 1498／0／2 | 99.87% | 99.87% | — |
| local → aggressive | 1500 | 800／0／700 | 53.33% | 53.33% | — |

</details>


<details>
<summary>B4．基础平坦MC／ISMCTS、预算与直接交手：3600局</summary>

来源：[expanded_mcts_queue_20261215/study/summary.json](generated_data/expanded_mcts_queue_20261215/study/summary.json)。
随机续局，每格200局，含共同对手、直接交手和MAPPO参照。

| 候选方 → 对手／配置 | 局数 | 胜／平／负 | 胜率 | 得分率 | 胜率95%区间 |
| --- | --- | --- | --- | --- | --- |
| flat_b256_vs_fixed | 200 | 8／0／192 | 4.00% | 4.00% | 1.50%～7.00% |
| flat_b256_vs_probability | 200 | 11／0／189 | 5.50% | 5.50% | 2.50%～9.00% |
| ismcts_b256_vs_fixed | 200 | 7／0／193 | 3.50% | 3.50% | 1.00%～6.00% |
| ismcts_b256_vs_probability | 200 | 13／0／187 | 6.50% | 6.50% | 3.50%～10.00% |
| flat_b1024_vs_fixed | 200 | 18／0／182 | 9.00% | 9.00% | 5.50%～13.00% |
| flat_b1024_vs_probability | 200 | 24／0／176 | 12.00% | 12.00% | 8.00%～16.50% |
| ismcts_b1024_vs_fixed | 200 | 13／0／187 | 6.50% | 6.50% | 3.50%～10.00% |
| ismcts_b1024_vs_probability | 200 | 13／0／187 | 6.50% | 6.50% | 3.50%～10.00% |
| flat_b4096_vs_fixed | 200 | 30／0／170 | 15.00% | 15.00% | 10.50%～19.50% |
| flat_b4096_vs_probability | 200 | 36／0／164 | 18.00% | 18.00% | 13.50%～22.50% |
| ismcts_b4096_vs_fixed | 200 | 38／0／162 | 19.00% | 19.00% | 14.50%～24.00% |
| ismcts_b4096_vs_probability | 200 | 57／0／143 | 28.50% | 28.50% | 23.50%～34.00% |
| ismcts_vs_flat_b256 | 200 | 127／0／73 | 63.50% | 63.50% | 57.00%～70.00% |
| ismcts_vs_flat_b1024 | 200 | 110／0／90 | 55.00% | 55.00% | 48.00%～61.50% |
| ismcts_vs_flat_b4096 | 200 | 107／0／93 | 53.50% | 53.50% | 48.50%～58.50% |
| ismcts_b1024_vs_mappo_centralized_seed11 | 100 | 4／0／96 | 4.00% | 4.00% | 1.00%～8.00% |
| ismcts_b1024_vs_mappo_centralized_seed22 | 100 | 9／0／91 | 9.00% | 9.00% | 4.00%～14.00% |
| ismcts_b1024_vs_mappo_centralized_seed33 | 100 | 7／0／93 | 7.00% | 7.00% | 3.00%～12.00% |
| ismcts_b1024_vs_mappo_local_seed11 | 100 | 11／0／89 | 11.00% | 11.00% | 5.00%～17.00% |
| ismcts_b1024_vs_mappo_local_seed22 | 100 | 7／0／93 | 7.00% | 7.00% | 3.00%～12.00% |
| ismcts_b1024_vs_mappo_local_seed33 | 100 | 10／0／90 | 10.00% | 10.00% | 5.00%～16.00% |

</details>


<details>
<summary>B5．纯模仿／模仿初始化／前期模仿约束：共同盲测</summary>

来源：[mappo_improvement_20261215/comparison.json](generated_data/mappo_improvement_20261215/comparison.json)。
每格600局，3训练种子；selected只按验证选择。模仿数据和监督训练是额外成本。

| 方法 | 对手 | 局数 | 平均胜率 |
| --- | --- | --- | --- |
| original_final | balanced | 600 | 57.67% |
| original_final | fixed | 600 | 60.50% |
| original_final | aggressive | 600 | 59.17% |
| original_final | random | 600 | 100.00% |
| imitation_only | balanced | 600 | 44.00% |
| imitation_only | fixed | 600 | 46.67% |
| imitation_only | aggressive | 600 | 45.83% |
| imitation_only | random | 600 | 100.00% |
| warmstart_final | balanced | 600 | 55.33% |
| warmstart_final | fixed | 600 | 62.83% |
| warmstart_final | aggressive | 600 | 56.83% |
| warmstart_final | random | 600 | 100.00% |
| warmstart_selected | balanced | 600 | 53.83% |
| warmstart_selected | fixed | 600 | 62.33% |
| warmstart_selected | aggressive | 600 | 54.33% |
| warmstart_selected | random | 600 | 100.00% |
| anchored_final | balanced | 600 | 55.83% |
| anchored_final | fixed | 600 | 63.33% |
| anchored_final | aggressive | 600 | 57.67% |
| anchored_final | random | 600 | 100.00% |
| anchored_selected | balanced | 600 | 54.83% |
| anchored_selected | fixed | 600 | 61.83% |
| anchored_selected | aggressive | 600 | 54.83% |
| anchored_selected | random | 600 | 100.00% |

</details>


<details>
<summary>B6．论文四组训练与MAPPO参照：共同盲测</summary>

来源：[paper_expanded_20261215/comparison.json](generated_data/paper_expanded_20261215/comparison.json)。
每格1200局、3训练种子；均值与逐模型JSON的胜局核对。final为主要结果，selected为验证选择结果。

| 候选方 → 对手／配置 | 局数 | 胜／平／负 | 胜率 | 得分率 | 胜率95%区间 |
| --- | --- | --- | --- | --- | --- |
| vdma_td1_final → balanced | 1200 | 567／0／633 | 47.25% | 47.25% | — |
| vdma_td1_final → fixed | 1200 | 637／0／563 | 53.08% | 53.08% | — |
| vdma_td1_final → aggressive | 1200 | 576／0／624 | 48.00% | 48.00% | — |
| vdma_td1_final → random | 1200 | 1200／0／0 | 100.00% | 100.00% | — |
| vdma_td8_final → balanced | 1200 | 579／0／621 | 48.25% | 48.25% | — |
| vdma_td8_final → fixed | 1200 | 620／0／580 | 51.67% | 51.67% | — |
| vdma_td8_final → aggressive | 1200 | 590／0／610 | 49.17% | 49.17% | — |
| vdma_td8_final → random | 1200 | 1198／0／2 | 99.83% | 99.83% | — |
| ac_td8_final → balanced | 1200 | 465／0／735 | 38.75% | 38.75% | — |
| ac_td8_final → fixed | 1200 | 502／0／698 | 41.83% | 41.83% | — |
| ac_td8_final → aggressive | 1200 | 468／0／732 | 39.00% | 39.00% | — |
| ac_td8_final → random | 1200 | 1200／0／0 | 100.00% | 100.00% | — |
| ac_td8_potential_final → balanced | 1200 | 594／0／606 | 49.50% | 49.50% | — |
| ac_td8_potential_final → fixed | 1200 | 657／0／543 | 54.75% | 54.75% | — |
| ac_td8_potential_final → aggressive | 1200 | 615／0／585 | 51.25% | 51.25% | — |
| ac_td8_potential_final → random | 1200 | 1200／0／0 | 100.00% | 100.00% | — |
| vdma_td1_selected → balanced | 1200 | 571／0／629 | 47.58% | 47.58% | — |
| vdma_td1_selected → fixed | 1200 | 615／0／585 | 51.25% | 51.25% | — |
| vdma_td1_selected → aggressive | 1200 | 575／0／625 | 47.92% | 47.92% | — |
| vdma_td1_selected → random | 1200 | 1200／0／0 | 100.00% | 100.00% | — |
| vdma_td8_selected → balanced | 1200 | 571／0／629 | 47.58% | 47.58% | — |
| vdma_td8_selected → fixed | 1200 | 625／0／575 | 52.08% | 52.08% | — |
| vdma_td8_selected → aggressive | 1200 | 586／0／614 | 48.83% | 48.83% | — |
| vdma_td8_selected → random | 1200 | 1198／0／2 | 99.83% | 99.83% | — |
| ac_td8_selected → balanced | 1200 | 472／0／728 | 39.33% | 39.33% | — |
| ac_td8_selected → fixed | 1200 | 490／0／710 | 40.83% | 40.83% | — |
| ac_td8_selected → aggressive | 1200 | 479／0／721 | 39.92% | 39.92% | — |
| ac_td8_selected → random | 1200 | 1198／0／2 | 99.83% | 99.83% | — |
| ac_td8_potential_selected → balanced | 1200 | 585／0／615 | 48.75% | 48.75% | — |
| ac_td8_potential_selected → fixed | 1200 | 649／0／551 | 54.08% | 54.08% | — |
| ac_td8_potential_selected → aggressive | 1200 | 600／0／600 | 50.00% | 50.00% | — |
| ac_td8_potential_selected → random | 1200 | 1199／0／1 | 99.92% | 99.92% | — |
| anchored_final → balanced | 1200 | 689／0／511 | 57.42% | 57.42% | — |
| anchored_final → fixed | 1200 | 721／0／479 | 60.08% | 60.08% | — |
| anchored_final → aggressive | 1200 | 685／0／515 | 57.08% | 57.08% | — |
| anchored_final → random | 1200 | 1200／0／0 | 100.00% | 100.00% | — |
| original_final → balanced | 1200 | 670／0／530 | 55.83% | 55.83% | — |
| original_final → fixed | 1200 | 689／0／511 | 57.42% | 57.42% | — |
| original_final → aggressive | 1200 | 677／0／523 | 56.42% | 56.42% | — |
| original_final → random | 1200 | 1200／0／0 | 100.00% | 100.00% | — |
| warmstart_final → balanced | 1200 | 650／0／550 | 54.17% | 54.17% | — |
| warmstart_final → fixed | 1200 | 684／0／516 | 57.00% | 57.00% | — |
| warmstart_final → aggressive | 1200 | 653／0／547 | 54.42% | 54.42% | — |
| warmstart_final → random | 1200 | 1200／0／0 | 100.00% | 100.00% | — |

</details>


<details>
<summary>B7．论文方法与MAPPO直接交手：1800局</summary>

来源：[paper_expanded_20261215/direct](generated_data/paper_expanded_20261215/direct)。
每行合计3训练种子各200局；覆盖同种子模型配对，不是全部3×3交叉。

| 候选方 → 对手／配置 | 局数 | 胜／平／负 | 胜率 | 得分率 | 胜率95%区间 |
| --- | --- | --- | --- | --- | --- |
| ac_td8_potential_final → original_final | 600 | 277／0／323 | 46.17% | 46.17% | — |
| vdma_td8_final → ac_td8_final | 600 | 352／0／248 | 58.67% | 58.67% | — |
| vdma_td8_final → original_final | 600 | 271／0／329 | 45.17% | 45.17% | — |

</details>

### 7.4 v0.3：实体牌、花色与判定


<details>
<summary>C1．最终牌组基础循环赛：1600局</summary>

来源：[physical_round_robin_v03_20261219/summary.json](generated_data/physical_round_robin_v03_20261219/summary.json)。
每格200局；搜索深度1、每步1隐藏世界，probability是原概率评分。

| 候选方 → 对手／配置 | 局数 | 胜／平／负 | 胜率 | 得分率 | 胜率95%区间 |
| --- | --- | --- | --- | --- | --- |
| main_random_fixed | 200 | 3／0／197 | 1.50% | 1.50% | 0.00%～3.50% |
| main_random_probability | 200 | 3／0／197 | 1.50% | 1.50% | 0.00%～3.50% |
| main_random_search | 200 | 12／0／188 | 6.00% | 6.00% | 3.00%～9.50% |
| main_fixed_probability | 200 | 98／0／102 | 49.00% | 49.00% | 43.50%～54.50% |
| main_fixed_search | 200 | 136／0／64 | 68.00% | 68.00% | 61.50%～74.00% |
| main_probability_search | 200 | 154／0／46 | 77.00% | 77.00% | 71.50%～82.00% |
| control_prior_probability | 200 | 100／0／100 | 50.00% | 50.00% | 47.50%～52.50% |
| control_prior_fixed | 200 | 104／0／96 | 52.00% | 52.00% | 46.50%～57.50% |

</details>


<details>
<summary>C2．联合实体牌概率推断：200局</summary>

来源：[physical_probability_v1_20261220/summary.json](generated_data/physical_probability_v1_20261220/summary.json)。
每格100局。按实际完成局数，不用设计文档中的更大目标充当样本数。

| 候选方 → 对手／配置 | 局数 | 胜／平／负 | 胜率 | 得分率 | 胜率95%区间 |
| --- | --- | --- | --- | --- | --- |
| physical_probability_vs_fixed | 100 | 44／0／56 | 44.00% | 44.00% | 36.00%～52.00% |
| physical_probability_vs_probability | 100 | 58／0／42 | 58.00% | 58.00% | 51.00%～65.00% |

</details>


<details>
<summary>C3．联合群攻收益消融：200局</summary>

来源：[physical_probability_joint_aoe_v2_20261220/summary.json](generated_data/physical_probability_joint_aoe_v2_20261220/summary.json)。
每格100局；不把v1目录0局的失败启动计入结果。

| 候选方 → 对手／配置 | 局数 | 胜／平／负 | 胜率 | 得分率 | 胜率95%区间 |
| --- | --- | --- | --- | --- | --- |
| joint_aoe_vs_physical_probability | 100 | 53／0／47 | 53.00% | 53.00% | 48.00%～58.00% |
| joint_aoe_vs_fixed | 100 | 51／0／49 | 51.00% | 51.00% | 44.00%～58.00% |

</details>


<details>
<summary>C4．MAPPO、VDMA、估计局面＋固定规则首次共同比赛：1200局</summary>

来源：[v03_machine_learning_20261220/formal_benchmark/summary.json](generated_data/v03_machine_learning_20261220/formal_benchmark/summary.json)。
单训练种子，每格200局；VDMA为8步回报。按左方视角展示，纠正旧口头摘要曾出现的方向反读。

| 候选方 → 对手／配置 | 局数 | 胜／平／负 | 胜率 | 得分率 | 胜率95%区间 |
| --- | --- | --- | --- | --- | --- |
| fixed → belief_fixed | 200 | 112／0／88 | 56.00% | 56.00% | 50.50%～61.50% |
| fixed → mappo | 200 | 91／0／109 | 45.50% | 45.50% | 39.50%～51.50% |
| fixed → vdma | 200 | 110／0／90 | 55.00% | 55.00% | 48.00%～62.00% |
| belief_fixed → mappo | 200 | 86／0／114 | 43.00% | 43.00% | 36.50%～49.50% |
| belief_fixed → vdma | 200 | 107／0／93 | 53.50% | 53.50% | 46.50%～60.00% |
| mappo → vdma | 200 | 113／0／87 | 56.50% | 56.50% | 50.50%～62.00% |

</details>


<details>
<summary>C5．估计局面＋固定规则：采样数量复验</summary>

来源：[v03_machine_learning_20261220/formal_sample_sweep/summary_samples_8.json](generated_data/v03_machine_learning_20261220/formal_sample_sweep/summary_samples_8.json)；[v03_machine_learning_20261220/formal_sample_sweep/summary_samples_24.json](generated_data/v03_machine_learning_20261220/formal_sample_sweep/summary_samples_24.json)；[v03_machine_learning_20261220/formal_sample_sweep/summary_samples_64.json](generated_data/v03_machine_learning_20261220/formal_sample_sweep/summary_samples_64.json)；[v03_machine_learning_20261220/formal_sample_sweep/summary_samples_128.json](generated_data/v03_machine_learning_20261220/formal_sample_sweep/summary_samples_128.json)。
每格200局，对纯固定规则；增加采样不保证单调变强。

| 候选方 → 对手／配置 | 局数 | 胜／平／负 | 胜率 | 得分率 | 胜率95%区间 |
| --- | --- | --- | --- | --- | --- |
| 8样本 → fixed | 200 | 93／0／107 | 46.50% | 46.50% | 41.00%～52.00% |
| 24样本 → fixed | 200 | 95／0／105 | 47.50% | 47.50% | 42.00%～53.00% |
| 64样本 → fixed | 200 | 103／0／97 | 51.50% | 51.50% | 45.50%～57.50% |
| 128样本 → fixed | 200 | 102／0／98 | 51.00% | 51.00% | 45.50%～56.50% |

</details>


<details>
<summary>C6．MAPPO／VDMA：12训练种子共同盲测</summary>

来源：[v03_multiseed_longrun_20261220/BLIND_TEST_RESULTS.md](generated_data/v03_multiseed_longrun_20261220/BLIND_TEST_RESULTS.md)。
每格2400局；交叉bootstrap覆盖训练和配对牌局种子。VDMA为单步TD，不与C4的8步模型混称。

| Match | Training seeds | Games | Mean win rate | 95% crossed-bootstrap CI |
|---|---:|---:|---:|---:|
| mappo_vs_fixed | 12 | 2400 | 55.5% | 51.0% to 60.0% |
| vdma_vs_fixed | 12 | 2400 | 48.2% | 43.6% to 52.9% |
| mappo_vs_vdma | 12 | 2400 | 59.2% | 55.9% to 62.5% |

</details>


<details>
<summary>C7．搜索深度1—5：2000局</summary>

来源：[v03_search_depth_20261220/summary.json](generated_data/v03_search_depth_20261220/summary.json)。
每格200局，material评分、每次1隐藏世界。

| 候选方 → 对手／配置 | 局数 | 胜／平／负 | 胜率 | 得分率 | 胜率95%区间 |
| --- | --- | --- | --- | --- | --- |
| material_d1_vs_fixed | 200 | 56／0／144 | 28.00% | 28.00% | 22.50%～33.50% |
| material_d1_vs_probability | 200 | 51／0／149 | 25.50% | 25.50% | 20.00%～31.00% |
| material_d2_vs_fixed | 200 | 75／0／125 | 37.50% | 37.50% | 31.50%～44.00% |
| material_d2_vs_probability | 200 | 64／0／136 | 32.00% | 32.00% | 26.50%～38.00% |
| material_d3_vs_fixed | 200 | 73／0／127 | 36.50% | 36.50% | 30.00%～43.50% |
| material_d3_vs_probability | 200 | 77／0／123 | 38.50% | 38.50% | 33.00%～44.50% |
| material_d4_vs_fixed | 200 | 79／0／121 | 39.50% | 39.50% | 34.50%～45.00% |
| material_d4_vs_probability | 200 | 79／0／121 | 39.50% | 39.50% | 33.00%～45.50% |
| material_d5_vs_fixed | 200 | 86／0／114 | 43.00% | 43.00% | 37.50%～49.00% |
| material_d5_vs_probability | 200 | 95／0／105 | 47.50% | 47.50% | 41.50%～54.00% |

</details>


<details>
<summary>C8．搜索深度5／6／7追加：240局</summary>

来源：[v03_search_depth_567_20261220/summary.json](generated_data/v03_search_depth_567_20261220/summary.json)。
每格40局，探索性小样本，不与200局批次直接排名。

| 候选方 → 对手／配置 | 局数 | 胜／平／负 | 胜率 | 得分率 | 胜率95%区间 |
| --- | --- | --- | --- | --- | --- |
| material_d5_vs_fixed | 40 | 19／0／21 | 47.50% | 47.50% | 37.50%～57.50% |
| material_d5_vs_probability | 40 | 17／0／23 | 42.50% | 42.50% | 27.50%～57.50% |
| material_d6_vs_fixed | 40 | 25／0／15 | 62.50% | 62.50% | 52.50%～75.00% |
| material_d6_vs_probability | 40 | 22／0／18 | 55.00% | 55.00% | 40.00%～67.50% |
| material_d7_vs_fixed | 40 | 21／0／19 | 52.50% | 52.50% | 37.50%～67.50% |
| material_d7_vs_probability | 40 | 19／0／21 | 47.50% | 47.50% | 37.50%～57.50% |

</details>


<details>
<summary>C9．搜索深度5／6／7独立复验：720局</summary>

来源：[v03_search_depth_567_replication_20261221/summary.json](generated_data/v03_search_depth_567_replication_20261221/summary.json)。
每格120局，共同种子换边；深度增加不保证单调改善。

| 候选方 → 对手／配置 | 局数 | 胜／平／负 | 胜率 | 得分率 | 胜率95%区间 |
| --- | --- | --- | --- | --- | --- |
| material_d5_vs_fixed | 120 | 53／0／67 | 44.17% | 44.17% | 36.67%～51.67% |
| material_d5_vs_probability | 120 | 52／0／68 | 43.33% | 43.33% | 35.83%～50.83% |
| material_d6_vs_fixed | 120 | 54／0／66 | 45.00% | 45.00% | 35.83%～53.33% |
| material_d6_vs_probability | 120 | 54／0／66 | 45.00% | 45.00% | 38.33%～51.67% |
| material_d7_vs_fixed | 120 | 52／0／68 | 43.33% | 43.33% | 35.83%～50.83% |
| material_d7_vs_probability | 120 | 46／0／74 | 38.33% | 38.33% | 30.83%～45.83% |

</details>


<details>
<summary>C10．概率＋固定规则：目标与门槛拆分</summary>

来源：[probability_fixed_diagnosis_20261221/summary.json](generated_data/probability_fixed_diagnosis_20261221/summary.json)。
每模式800局，对纯固定规则；fixed为同策略流程控制。离线评分诊断收益不是实战胜率。

| 候选方 → 对手／配置 | 局数 | 胜／平／负 | 胜率 | 得分率 | 胜率95%区间 |
| --- | --- | --- | --- | --- | --- |
| fixed → fixed | 800 | 400／0／400 | 50.00% | 50.00% | 50.00%～50.00% |
| target_only → fixed | 800 | 387／0／413 | 48.38% | 48.38% | 47.12%～49.50% |
| gate_only → fixed | 800 | 370／0／430 | 46.25% | 46.25% | 43.88%～48.75% |
| combined → fixed | 800 | 364／0／436 | 45.50% | 45.50% | 42.88%～48.12% |

</details>


<details>
<summary>C11．延迟锦囊评分调参：独立盲测</summary>

来源：[delayed_fixed_tuning_20261221/summary.json](generated_data/delayed_fixed_tuning_20261221/summary.json)。
每格800局；cost_only改成本，gain_only改收益，combined/extended为冻结组合。

| 候选方 → 对手／配置 | 局数 | 胜／平／负 | 胜率 | 得分率 | 胜率95%区间 |
| --- | --- | --- | --- | --- | --- |
| fixed → fixed | 800 | 400／0／400 | 50.00% | 50.00% | 50.00%～50.00% |
| original → fixed | 800 | 395／0／405 | 49.38% | 49.38% | 46.88%～51.88% |
| cost_only → fixed | 800 | 397／0／403 | 49.62% | 49.62% | 47.12%～52.12% |
| gain_only → fixed | 800 | 408／0／392 | 51.00% | 51.00% | 48.75%～53.25% |
| combined → fixed | 800 | 407／0／393 | 50.88% | 50.88% | 48.62%～53.12% |
| extended → fixed | 800 | 408／0／392 | 51.00% | 51.00% | 48.62%～53.37% |
| extended_vs_original → original | 800 | 411／0／389 | 51.38% | 51.38% | 49.25%～53.37% |

</details>


<details>
<summary>C12．战术评分单因素筛选后的独立测试</summary>

来源：[tactical_fixed_screen_20261221/summary.json](generated_data/tactical_fixed_screen_20261221/summary.json)。
每格300局；selected与anchor相同，不是两份独立证据。

| 候选方 → 对手／配置 | 局数 | 胜／平／负 | 胜率 | 得分率 | 胜率95%区间 |
| --- | --- | --- | --- | --- | --- |
| fixed → fixed | 300 | 150／0／150 | 50.00% | 50.00% | 50.00%～50.00% |
| original → fixed | 300 | 142／0／158 | 47.33% | 47.33% | 43.33%～51.33% |
| anchor → fixed | 300 | 148／0／152 | 49.33% | 49.33% | 45.33%～53.33% |
| selected → fixed | 300 | 148／0／152 | 49.33% | 49.33% | 45.33%～53.33% |
| selected_vs_original → original | 300 | 157／0／143 | 52.33% | 52.33% | 49.33%～55.33% |
| selected_vs_anchor → anchor | 300 | 150／0／150 | 50.00% | 50.00% | 50.00%～50.00% |

</details>


<details>
<summary>C13．战术参数组合：独立测试</summary>

来源：[tactical_combinations_20261221/summary.json](generated_data/tactical_combinations_20261221/summary.json)。
每格400局；mix_1000提高伤害收益，mix_1010再降低群攻成本，mix_1001再降低决斗成本。最终测试未重新选参。

| 候选方 → 对手／配置 | 局数 | 胜／平／负 | 胜率 | 得分率 | 胜率95%区间 |
| --- | --- | --- | --- | --- | --- |
| anchor → fixed | 400 | 201／0／199 | 50.25% | 50.25% | 47.00%～53.75% |
| original → fixed | 400 | 199／0／201 | 49.75% | 49.75% | 46.00%～53.50% |
| single_mix_1000 → fixed | 400 | 205／0／195 | 51.25% | 51.25% | 48.00%～54.75% |
| combo_mix_1010 → fixed | 400 | 207／0／193 | 51.75% | 51.75% | 48.50%～55.25% |
| combo_mix_1001 → fixed | 400 | 206／0／194 | 51.50% | 51.50% | 48.25%～54.75% |
| best_combo_vs_anchor → anchor | 400 | 204／0／196 | 51.00% | 51.00% | 49.25%～52.75% |

</details>


<details>
<summary>C14．结构性概率改进：独立盲测</summary>

来源：[v03_improvement_20261221/probability/summary.json](generated_data/v03_improvement_20261221/probability/summary.json)。
每格400局；structure_111为收益修正＋开放候选＋溢出修正，未开启跨牌型统一排序。

| 候选方 → 对手／配置 | 局数 | 胜／平／负 | 胜率 | 得分率 | 胜率95%区间 |
| --- | --- | --- | --- | --- | --- |
| anchor → fixed | 400 | 195／0／205 | 48.75% | 48.75% | 45.25%～52.25% |
| combined → fixed | 400 | 194／0／206 | 48.50% | 48.50% | 45.00%～52.00% |
| structure_111 → fixed | 400 | 219／0／181 | 54.75% | 54.75% | 50.75%～58.75% |
| structured_vs_anchor → anchor | 400 | 228／0／172 | 57.00% | 57.00% | 53.50%～60.50% |

</details>


<details>
<summary>C15．MAPPO长训练／模仿增强：4800局共同测试</summary>

来源：[v03_improvement_20261221/benchmark/summary.json](generated_data/v03_improvement_20261221/benchmark/summary.json)。
每格600局，3训练种子。old为原约30万节点模型，long为原方法约200万节点，imitation为纯模仿，warm为模仿增强。probability对手是独立验证选出的structure_111，不是C1的原概率评分。

| 配置 | 训练种子 | 局数 | 胜局 | 平均胜率 | 交叉bootstrap 95%区间 |
| --- | --- | --- | --- | --- | --- |
| old_vs_fixed | 3 | 600 | 353 | 58.83% | 53.00%～64.50% |
| old_vs_probability | 3 | 600 | 297 | 49.50% | 43.17%～55.50% |
| long_vs_fixed | 3 | 600 | 359 | 59.83% | 53.50%～65.67% |
| long_vs_probability | 3 | 600 | 304 | 50.67% | 43.00%～58.00% |
| imitation_vs_fixed | 3 | 600 | 237 | 39.50% | 35.00%～44.17% |
| imitation_vs_probability | 3 | 600 | 215 | 35.83% | 30.00%～42.00% |
| warm_vs_fixed | 3 | 600 | 326 | 54.33% | 48.00%～60.67% |
| warm_vs_probability | 3 | 600 | 296 | 49.33% | 43.50%～55.00% |

</details>


#### C16．MCTS四配置优化：2880局，已全部完成

来源：[v03_mcts_optimization_formal_20261222/summary.json](generated_data/v03_mcts_optimization_formal_20261222/summary.json)。
每格120局，60种子交换阵营；b1024/b4096/b16384为模拟引擎步数，不是树深度。probability对手为structure_111。相同步数不是相同时间；本表替代此前93%进度时的未完成结果。

| 候选方 → 对手／配置 | 局数 | 胜／平／负 | 胜率 | 得分率 | 胜率95%区间 |
| --- | --- | --- | --- | --- | --- |
| random_material_b1024_vs_fixed | 120 | 30／0／90 | 25.00% | 25.00% | 18.33%～31.67% |
| random_material_b1024_vs_probability | 120 | 19／0／101 | 15.83% | 15.83% | 9.17%～22.50% |
| random_material_b4096_vs_fixed | 120 | 35／0／85 | 29.17% | 29.17% | 22.50%～35.83% |
| random_material_b4096_vs_probability | 120 | 30／0／90 | 25.00% | 25.00% | 17.50%～32.50% |
| random_material_b16384_vs_fixed | 120 | 52／0／68 | 43.33% | 43.33% | 35.83%～51.67% |
| random_material_b16384_vs_probability | 120 | 51／0／69 | 42.50% | 42.50% | 34.17%～50.83% |
| rule_material_b1024_vs_fixed | 120 | 42／0／78 | 35.00% | 35.00% | 25.83%～44.17% |
| rule_material_b1024_vs_probability | 120 | 33／0／87 | 27.50% | 27.50% | 20.83%～34.17% |
| rule_material_b4096_vs_fixed | 120 | 60／0／60 | 50.00% | 50.00% | 42.50%～57.50% |
| rule_material_b4096_vs_probability | 120 | 50／0／70 | 41.67% | 41.67% | 35.00%～48.33% |
| rule_material_b16384_vs_fixed | 120 | 73／0／47 | 60.83% | 60.83% | 54.17%～67.50% |
| rule_material_b16384_vs_probability | 120 | 75／0／45 | 62.50% | 62.50% | 55.00%～70.00% |
| prior_rule_material_b1024_vs_fixed | 120 | 47／0／73 | 39.17% | 39.17% | 30.83%～47.50% |
| prior_rule_material_b1024_vs_probability | 120 | 34／0／86 | 28.33% | 28.33% | 22.50%～34.17% |
| prior_rule_material_b4096_vs_fixed | 120 | 69／0／51 | 57.50% | 57.50% | 49.17%～65.83% |
| prior_rule_material_b4096_vs_probability | 120 | 58／0／62 | 48.33% | 48.33% | 41.67%～55.83% |
| prior_rule_material_b16384_vs_fixed | 120 | 81／0／39 | 67.50% | 67.50% | 60.00%～75.00% |
| prior_rule_material_b16384_vs_probability | 120 | 76／0／44 | 63.33% | 63.33% | 55.83%～70.83% |
| rule_tactical_b1024_vs_fixed | 120 | 40／0／80 | 33.33% | 33.33% | 25.00%～41.67% |
| rule_tactical_b1024_vs_probability | 120 | 31／0／89 | 25.83% | 25.83% | 19.17%～32.50% |
| rule_tactical_b4096_vs_fixed | 120 | 61／0／59 | 50.83% | 50.83% | 44.17%～57.50% |
| rule_tactical_b4096_vs_probability | 120 | 50／0／70 | 41.67% | 41.67% | 34.17%～49.17% |
| rule_tactical_b16384_vs_fixed | 120 | 70／0／50 | 58.33% | 58.33% | 50.00%～66.67% |
| rule_tactical_b16384_vs_probability | 120 | 64／0／56 | 53.33% | 53.33% | 45.83%～60.83% |

**本轮可读结论：**最高预算16384下，随机续局对固定规则／结构概率为43.33%／42.50%；规则续局为60.83%／62.50%；规则续局＋根先验为67.50%／63.33%；规则续局＋战术评分为58.33%／53.33%。规则续局改善较明确，但根先验相对仅规则续局的额外优势尚不稳定，战术评分未显示进一步改善。这里没有MCTS与MAPPO同批直接对战，不能据不同批次百分数宣称全面超过MAPPO。

### 7.5 收录边界与复查

- 按实验批次列主要已完成结果，不逐点罗列学习曲线的中期验证，也不将所有调参训练／筛选分数混入最终成绩。A2是明确标记的独立验证，A7和C8是明确标记的历史小样本。
- 失败启动、0局、smoke／pilot／preflight、重复冻结源码、未完成旧恢复汇总不重复计入。预测Brier、动作一致率、合法性测试与离线模拟收益均不是实战胜率。
- 来源链接指向原汇总或逐模型数据；更详细的参数、置信区间算法和逐局记录在同批目录。各表保留原配置名以便对应源码；没有原合并区间时留空，不用简单二项区间替代相关样本统计。
- 本节为对既有结果的静态核对，没有重新运行比赛、调参或训练。后续实验完成后应新增独立批次，不静默覆盖旧成绩。
