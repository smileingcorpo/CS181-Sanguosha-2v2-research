# 2v2 三国杀智能体研究工作区

- [三国杀2v2简化版游戏规则（真人玩家版）](docs/rules/CURRENT_GAME_RULES.md)
- [游戏引擎代码索引](docs/rules/GAME_ENGINE_CODE_INDEX.md)
- [对局运行、智能体接入与评估代码索引](docs/experiments/RUNTIME_AND_EVALUATION_CODE_INDEX.md)

## 当前代码的功能分层

- `sgs2v2/`：运行时核心库——简化规则引擎、可见信息下的概率推断与采样、启发式智能体、基础 rollout 智能体。
- `experiments/`：数据生成、概率校准、参数调优、基准赛和分析脚本。建议从项目根目录以 `python -m experiments.<模块名>` 运行。
- `tests/`：全部自动化测试。统一运行：`python -m unittest discover -s tests -v`。
- `generated_data/`：生成的数据集、校准器、评测报告。审计标签仅供训练/评估，不得输入实战策略。
- `docs/rules/`：简化规则及规则文件；`docs/papers/`：参考论文；`docs/experiments/`：实验记录；`docs/presentation/`：演示材料。
- `examples/`：与当前三国杀实验无关的旧示例程序。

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
| 概率推断 + 对抗搜索 | 统一阵营效用；最大/最小节点；深度/剪枝/叶子评价；隐藏状态信念处理 | 已实现 `BeliefSearchAgent`：采样世界＋全宽限深阵营 minimax；深度与评估函数分开测试，8小时后台实验正在运行 |
| 概率推断 + MCTS/ISMCTS | 信息集节点表示、节点统计量、选择/扩展/模拟/回传、合法动作处理和预算控制 | 尚未实现；当前采样器可复用 |
| PPO/MAPPO | 固定长度向量化观测与动作编码、动作掩码、轨迹缓存、奖励/优势计算、Actor/Critic、训练与检查点接口 | 尚未实现 |

## 重要边界

概率校准器学习的是牌持有概率的映射，不是出牌策略；当前启发式参数是人工规则，不是通过强化学习训练所得。`BeliefRolloutAgent` 使用隐藏状态采样并随机模拟到终局，是简单确定化 rollout，不是 MCTS，也不能把它的结果说成树搜索效果。

## 主要入口

```powershell
# 全量测试
python -m unittest discover -s tests -v

# 一组配对胜率评估（工作量适中）
python -m experiments.agent_benchmark --opponent balanced --games-per-side 100 --seed 50000

# 基础概率 + 随机 rollout 的配对胜率评测（每种对手100局）
python -m experiments.benchmark_belief_rollout --samples 4 --games-per-side 50 --seed 870000 --out generated_data/belief_rollout_new_run.json

# 概率推断开关 × 评分参数的配对消融（600局）
python -m experiments.ablate_probability_inference --games-per-side 50 --seed 910000 --out generated_data/probability_inference_ablation_new.json

# 概率推断信息来源分层对比（600局）
python -m experiments.ablate_probability_evidence --games-per-side 50 --seed 920000 --out generated_data/probability_prior_evidence_new.json

# 运行概率 + rollout 智能体可在 Python 中导入
from sgs2v2.engine import Game
from sgs2v2.belief_rollout_agent import BeliefRolloutAgent
```



## 评分实验复核（2026-12-09）

- [对比方式、行动级诊断及统计解释](docs/experiments/SCORING_COMPARISON_AUDIT_20261209.md)
- [原900局评分消融实验](docs/experiments/SCORING_INFERENCE_ABLATION_LOG.md)

## 搜索树实验（2026-12-09）

- [算法、公式、分深度和评估函数实验日志](docs/experiments/BELIEF_SEARCH_DEPTH_EXPERIMENT_20261209.md)
- [后台实验实时进度](generated_data/search_tree_longrun_20261209/STATUS.md)
- 算法入口：`sgs2v2.belief_search_agent.BeliefSearchAgent`，只接收当前玩家的可见观测。

## Git 保存范围

版本库保存源码、测试、规则与代码索引、实验说明、正式图表，以及 `generated_data/` 顶层的小型 JSON 报告和概率校准参数。原始 JSONL 数据、实验运行子目录（含逐局检查点和源码快照）、进程记录、日志与缓存通过 `.gitignore` 排除，仍保留在本机。仅克隆版本库不会恢复这些被忽略的原始数据与实验进度。
