# 对局运行、智能体接入与评估代码索引

配套阅读：[游戏引擎代码索引](../rules/GAME_ENGINE_CODE_INDEX.md)。本文只说明工作区现有文件的作用和实际调用关系，不修改代码结构。

## 1. 如何把一局游戏运行起来

引擎处理规则，外部调用者负责反复取得当前决策者、请求动作，再将动作交回引擎。现阶段没有独立且统一的比赛运行器，这个循环分别写在界面与各评测脚本中。

| 文件 | 作用与主要入口 |
|---|---|
| [`viewer/server.py`](../../viewer/server.py) | 可视化对局后端。`make_agent()` 创建智能体，`start_game()` 创建对局，`step_game()` 请求并执行一次动作，`snapshot()` 提供界面数据 |
| [`viewer/index.html`](../../viewer/index.html) | 浏览器界面，显示手牌、体力、算法说明、动作记录，提供单步和自动播放控制 |
| [`viewer/README.md`](../../viewer/README.md) | 界面运行说明 |
| [`experiments/agent_benchmark.py`](../../experiments/agent_benchmark.py) | 无界面的启发式智能体对局。`_play()` 跑一局，`evaluate()` 批量换边并汇总 |
| [`experiments/benchmark_belief_rollout.py`](../../experiments/benchmark_belief_rollout.py) | 随机推演智能体专用的对局与评测入口，`play_game()` 跑一局 |
| [`experiments/benchmark_search_depth.py`](../../experiments/benchmark_search_depth.py) | 搜索对局、深度及叶子评价函数比较，同时记录搜索成本和检查点 |

界面运行命令（项目根目录）：

```powershell
python -B -m viewer.server
```

然后访问 http://127.0.0.1:8765/ 。界面展示四人的手牌供人观察；策略使用的信息范围仍由对应智能体代码决定。

## 2. 智能体实现与接入方式

| 文件 | 实现内容 | 当前调用方式 |
|---|---|---|
| [`sgs2v2/heuristic_agent.py`](../../sgs2v2/heuristic_agent.py) | `HeuristicAgent`：概率推断结合固定动作评分；`AgentParams` 定义可调评分权重 | `agent.choose_action(obs)` |
| [`sgs2v2/belief_rollout_agent.py`](../../sgs2v2/belief_rollout_agent.py) | `BeliefRolloutAgent`：采样隐藏手牌，对每个候选动作进行随机后续对局，比较平均终局得分 | `agent.choose_action(game, seat)` |
| [`sgs2v2/belief_search_agent.py`](../../sgs2v2/belief_search_agent.py) | `BeliefSearchAgent`：采样隐藏局面，再进行限深阵营 minimax 和 alpha-beta 剪枝；`evaluate_state()` 为叶子评分 | `agent.choose_action(obs)` |

随机基线目前没有单独的 `RandomAgent` 文件，而是在调用者中从合法动作列表均匀抽取一个动作。

`obs` 应由 `game.observe(seat)` 生成，智能体返回一个引擎认可的动作字典。返回后由调用者执行 `game.step(action)`，并重新确认当前决策者；决策点包括出牌、响应闪、救援和弃牌。

**当前接口尚未完全统一。** 旧版 rollout 接收整个游戏对象用于复制模拟，但会根据观测重新采样并替换其他手牌与牌堆。它与仅接收观测的接口不同，相关信息边界仍需结合实现与测试审查。界面在 `step_game()` 中对 rollout 单独分派。

接入新算法时，优先采用 `choose_action(obs)`；需要在界面运行，还需更新 `viewer/server.py` 的智能体创建与分派及前端选项。需要批量评测，则须接入相应评测脚本；目前没有只注册一次便能在所有入口通用的插件系统。`round_robin_benchmark.py` 也尚未统一接入所有算法。

## 3. 智能体依赖的公共辅助代码

| 文件 | 职责 |
|---|---|
| [`sgs2v2/probability_inference.py`](../../sgs2v2/probability_inference.py) | 超几何持牌概率计算、结合已知牌的推断，以及可选概率校准器的加载与应用 |
| [`sgs2v2/private_card_knowledge.py`](../../sgs2v2/private_card_knowledge.py) | 从本人可见记录中跟踪其他玩家已知的牌，并提供条件概率辅助函数 |
| [`sgs2v2/belief_sampling.py`](../../sgs2v2/belief_sampling.py) | 按未见牌池、各人手牌数量和已知牌约束，采样可能的隐藏手牌，供 rollout 和搜索使用 |
| [`sgs2v2/action_value.py`](../../sgs2v2/action_value.py) | 简单响应概率与期望动作价值计算，主要用于分析示例；不是当前 `HeuristicAgent` 主评分函数的位置 |

未见牌池计算 `visible_unseen_counts()`、观测到持牌概率的转换 `observe_beliefs()` 目前仍位于 `heuristic_agent.py`。搜索和 rollout 会复用其中部分函数，因此这些辅助功能尚未全部独立拆出。

概率校准模型属于可选依赖。默认启发式策略、搜索和随机推演都可以在没有预先生成数据集、没有训练模型文件的情况下运行。当前没有 PPO/MAPPO 或 MCTS 的已实现入口。

## 4. 胜率比较和实验评估

| 文件 | 比较内容 |
|---|---|
| [`experiments/agent_benchmark.py`](../../experiments/agent_benchmark.py) | 启发式策略对随机或不同参数风格的启发式对手；同一随机种子换边，计算平均得分与配对置信区间 |
| [`experiments/round_robin_benchmark.py`](../../experiments/round_robin_benchmark.py) | 随机、不同启发式参数风格及概率校准版本的循环赛；当前不是所有算法的通用循环赛 |
| [`experiments/benchmark_belief_rollout.py`](../../experiments/benchmark_belief_rollout.py) | 基础隐藏手牌采样加随机推演的对局表现 |
| [`experiments/benchmark_search_positions.py`](../../experiments/benchmark_search_positions.py) | 在选定局面中检查不同深度和叶子评价设置的动作选择及搜索成本 |
| [`experiments/benchmark_search_depth.py`](../../experiments/benchmark_search_depth.py) | 搜索深度、叶子评价函数、胜负表现、耗时、搜索节点及剪枝统计 |
| [`experiments/continue_search_factorial.py`](../../experiments/continue_search_factorial.py) | 读取已有搜索实验结果、补齐配对种子并续跑，更新汇总和曲线 |
| [`experiments/ablate_probability_inference.py`](../../experiments/ablate_probability_inference.py) | 概率推断开关与评分参数的消融比较 |
| [`experiments/ablate_probability_evidence.py`](../../experiments/ablate_probability_evidence.py) | 牌堆先验、当前可见信息、历史已知牌等信息来源的比较 |
| [`experiments/ablate_scoring_inference.py`](../../experiments/ablate_scoring_inference.py) | 不同评分设置与推断设置的组合比较 |
| [`experiments/audit_scoring_comparison.py`](../../experiments/audit_scoring_comparison.py) | 复核评分比较的方法与行为差异 |
| [`experiments/visualize_completed_experiments.py`](../../experiments/visualize_completed_experiments.py) | 读取已有结果，生成正式图表；绘图依赖 NumPy 和 Matplotlib |

注意指标名称：多个脚本使用胜 1、平 0.5、负 0 的平均得分 `score_rate`。它等于“纯胜率 + 0.5 × 平局率”，有平局时不能直接称为纯胜率。搜索等评测还保存实际胜、负、平统计，解释结果时应以相应字段为准。

例如，以下命令是 50 个种子、每个种子换边两局，共 100 局，比较默认启发式策略与随机对手。这里只提供运行入口，本次整理没有启动新评测：

```powershell
python -B -m experiments.agent_benchmark --opponent random --games-per-side 50 --seed 50000 --out generated_data/heuristic_vs_random_100.json
```

## 5. 数据生成、结果与测试

这些文件是研究辅助部分，不是运行一局对战的必需项：

- [`experiments/generate_probability_samples.py`](../../experiments/generate_probability_samples.py)：运行随机对局，生成概率研究的可见输入和审计标签。
- [`experiments/generate_probability_samples_v3.py`](../../experiments/generate_probability_samples_v3.py)：生成显式考虑可见历史已知牌的数据。
- [`experiments/generate_agent_dataset.py`](../../experiments/generate_agent_dataset.py)：生成启发式智能体行动的数据。
- `experiments/evaluate_probability_calibration.py` 等：评估概率预测质量；与对战胜率评估分别看待。
- `experiments/audit_probability_dataset.py`：检查数据的信息边界；审计标签包含隐藏真值，不应作为实战输入。
- `generated_data/`：数据、参数文件、逐局记录、检查点与评测报告。
- `docs/experiments/`：实验过程与结论说明。
- `docs/figures/experiment_results_20261210/`：已完成实验的正式图表。
- `tests/`：统一存放引擎、概率推断、采样、智能体与评测工具的自动化测试。相关文件包括 `test_heuristic_agent.py`、`test_belief_sampling.py`、`test_belief_rollout_agent.py`、`test_belief_search_agent.py` 和 `test_search_benchmark.py`。

推荐查阅顺序：引擎 → `heuristic_agent.py` → `agent_benchmark.py` → 所研究算法的实现及专用评测入口。需要可视化演示时，再看 `viewer/`。