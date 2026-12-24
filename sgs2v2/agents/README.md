# 智能体实现目录

完整的分规则版本说明、算法变体和现存源代码索引见[算法实现总览](../../ALGORITHMS_README.md)。


| 子目录 | 主要实现 | 是否训练 |
|---|---|---|
| `probability/` | `agent.py`：可见信息推断＋人工固定评分 | 基础版不训练 |
| `rollout/` | `agent.py`：采样隐藏局面＋随机完整推演 | 不训练 |
| `search/` | `agent.py`：限深 minimax；`budgeted.py`：软限时迭代加深 | 不训练 |
| `mcts/` | `agent.py`：根观察者信息集MCTS；`common.py`：共同采样、预算和截断评分 | 不训练 |
| `mappo/` | `features.py`、`networks.py`、`agent.py`：共享出牌网络与集中评估 | 在线对局训练 |

通用推断和采样在上级包的 `sgs2v2/inference/`；规则在 `sgs2v2/engine.py`。MAPPO 采集与更新在 `experiments/training/`，训练检查点在 `generated_data/`，不放进源码目录。

各智能体以 `choose_action(obs)` 决策；历史随机 rollout 仍使用 `choose_action(game)` 接口，其采样信息边界另有测试。不要把真实对局完整状态直接交给其他实战策略。

从项目根目录导入示例：

```python
from sgs2v2.agents.probability.agent import HeuristicAgent
from sgs2v2.agents.search.agent import BeliefSearchAgent
from sgs2v2.agents.search.budgeted import BudgetedBeliefSearchAgent
from sgs2v2.agents.mappo.agent import MAPPOAgent
```

详见 `docs/experiments/RESEARCH_2_3_5_20261211.md`。2026-12-12已新增独立的根观察者ISMCTS变体，以及 `rollout/budgeted.py` 等预算平坦对照；原始随机推演和对抗搜索仍不称作MCTS。详见 `docs/experiments/ISMCTS_BUDGET_STUDY_20261212.md`。
论文思路适配新增于 `paper_vdma/`：共享GRU Actor、单调分解V的core适配，以及无分解Recurrent AC消融对照。不是完整论文复现，也不是PPO。训练/排队入口统一在 `experiments/training/paper_vdma/`，详细边界见 `docs/experiments/PAPER_BASELINE_ADAPTATION_20261212.md`。

2026-12-15新增`baselines/`：`random.py`为带独立随机种子的合法动作基线，`fixed.py`为无需概率推断和搜索的固定优先级基线。两者均不训练，接口为`choose_action(obs)`。扩展规则基础对照与推断信息控制见`docs/experiments/EXPANDED_BASELINES_20261215.md`。
