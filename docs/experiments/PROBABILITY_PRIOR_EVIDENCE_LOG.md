# 概率推断中的先验与信息证据：分层对局实验日志（2026-12-08）

## 研究问题与术语

历史记录和当前局面不是两种互斥的概率推断。它们都是关于隐藏手牌的可见信息。贝叶斯写法中，牌堆构成和手牌张数给出基础先验；当前公开牌张变化、历史中能确定归属的牌作为证据，形成决策时的后验：

`P(隐藏手牌 | 当前公开牌面、可见历史) ∝ P(证据 | 隐藏手牌) × P(隐藏手牌 | 牌堆构成、手牌张数)`

“历史信息为先验”可以口语上理解为：把此前历史压缩成当前决策前的信念状态。但严格说，历史原始记录仍是证据；当其已被吸收进当前信念，才可作为下一轮更新的先前信念。本实验因此按**逐步增加的信息证据**区分条件，而不称为不同种类的推断方法。

## 三种信息层次

四种玩家都使用完全相同的 `AgentParams()` 默认评分公式，只更换隐藏手牌概率的输入：

1. `deck_prior`（牌堆基础先验）：按全牌堆组成和当前隐藏手牌张数计算超几何概率，不使用本局已出的牌和历史。
2. `state_only`（当前公开状态）：再使用行动者当前可见的手牌、弃牌堆、装备区及待结算公开牌，重算未知牌池；不使用历史中“具体是哪张牌转移到哪个座位”的信息。
3. `history_plus_state`（状态＋历史）：在当前公开未知牌池基础上，再根据行动者可见历史追踪仍可确定持有者的具体牌（例如行动者参与的随机手牌转移）。不使用校准器，也不读取真实隐藏手牌。

因此，`deck_prior → state_only` 检验当前牌面耗竭信息的增量；`state_only → history_plus_state` 检验可追踪的座位特定历史牌信息的增量。历史证据必须结合当前有效牌池，不能脱离现状单独条件化。

## 实验设置

- 评分固定为 `AgentParams()` 默认值；没有参数调优、训练或搜索。
- 三种模式两两对战各100局（50个种子、交换阵营），共300局；另外每种模式对随机策略100局，共300局。总计600局。
- 队友共用模式和参数，但每人只使用自己的 `observe(seat)`。随机方从合法动作中均匀抽取。
- 胜1、平0.5、负0。模式对战使用种子配对bootstrap 3000次，列出第一种模式得分率95%区间。
- 正式数据和每局逐条结果见 `generated_data/probability_prior_evidence_experiment_20261208.json`。

## 结果

### 信息层次直接对比（每组100局）

| 对战（第一项为统计对象） | 胜/平/负 | 胜率/得分率 | 配对bootstrap 95%区间 |
|---|---:|---:|---:|
| `deck_prior` vs `state_only` | 49/0/51 | 49% | 45%–53% |
| `deck_prior` vs `history_plus_state` | 52/0/48 | 52% | 46%–57% |
| `state_only` vs `history_plus_state` | 51/0/49 | 51% | 47%–55% |

这些100局结果没有显示加入当前状态或可追踪历史牌信息能稳定提高胜率。差异很小，区间跨越五五开。不能由此得出“概率推断无效”：三组仍使用同一套启发式评分，而牌局随机性、评分函数质量及当前模型只追踪有限的历史信息都会影响结果。

### 随机策略基线（每组100局）

| 智能体模式 | 胜/平/负 | 胜率 |
|---|---:|---:|
| `deck_prior` | 100/0/0 | 100% |
| `state_only` | 100/0/0 | 100% |
| `history_plus_state` | 100/0/0 | 100% |

这表明三种固定评分智能体都远强于本环境中的纯随机合法动作策略，但不能区分三种信息层次的强弱。bootstrap在全胜样本下区间退化为100%，不能视为真实胜率确定为100%；该组只作弱对手 sanity baseline。

## 实现和执行记录

- 修改 `sgs2v2/agents/probability/agent.py`：`HeuristicAgent(..., inference_mode=...)` 现支持 `deck_prior`、`state_only`、`history_plus_state`。默认仍使用历史＋当前公开状态；旧参数名 `prior_only`、`full` 保留为兼容别名。
- `experiments/evaluation/ablate_probability_evidence.py`：三层信息模式的配对对战与随机基线，逐局检查点，支持 `--resume`。
- `tests/evaluation/test_probability_inference_ablation.py`：验证牌堆先验不受本局弃牌影响、当前公开牌面会影响 `state_only`、历史精确牌信息只影响 `history_plus_state`、代理仍输出合法动作。全量测试43项通过。
- 运行命令：`python -m experiments.evaluation.ablate_probability_evidence --games-per-side 50 --seed 920000 --out generated_data/probability_prior_evidence_experiment_20261208.json`。
- 运行共600局，全部完成；无中断、无重复记录。原先的“推断模式×调参”实验仍独立保留在 `PROBABILITY_INFERENCE_ABLATION_LOG.md`，不可与本次信息来源分层实验混为同一结论。

## 代码/结果文件

- 概率信息模式：`sgs2v2/agents/probability/agent.py`
- 实验脚本：`experiments/evaluation/ablate_probability_evidence.py`
- 测试：`tests/evaluation/test_probability_inference_ablation.py`
- 逐局JSON及汇总：`generated_data/probability_prior_evidence_experiment_20261208.json`
