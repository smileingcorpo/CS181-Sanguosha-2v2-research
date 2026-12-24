# 概率推断基线 v1（简化三国杀 2v2）

## 目标与范围

这是一个可运行、可评估的**隐藏手牌概率基线**，不是完整出牌智能体。对一个行动者和一个手牌数为 `h` 的对手，它估计对手至少有一张指定牌的概率。当前重点估计【闪】和【桃】。

它不评价某个动作是否正确，不训练出牌策略，也不利用审计标签在实战时偷看隐藏牌。

## 估计方法

行动者先构造自己视角下的未知牌池：从整副牌中扣除自己的手牌、弃牌堆、结算区和所有人的装备牌。对于未知牌总数 `N`、目标牌张数 `K`、目标玩家手牌数 `h`，基础估计为：

`P(至少一张目标牌) = 1 - C(N-K, h) / C(N, h)`

`probability_inference.py` 中用等价的连乘形式计算，避免大组合数。可选 Platt 校准将基础概率 `p` 转换为 `sigmoid(scale * logit(p) + bias)`。

### 信息边界和近似

- 推断输入只能包含当前行动者可见的信息；模块不接收完整游戏状态或审计标签。
- `unseen_counts` 必须扣除行动者自己的手牌及所有公开已知牌。
- 当前 v1 **没有追踪行动者因历史私下获得而已知的对手手牌牌面**，例如某些【顺手牵羊】结算后的私人知情；因此未知牌均匀分配是假设，不是严格完整的信息集推断。
- 对手行动、弃牌策略可能与手牌内容有关，故简单超几何模型并非对任意策略都精确。
- 校准参数只适用于本模拟器、当前牌组和随机合法策略生成的数据分布，换策略/规则须重新评估。

## 运行方式

### 1. 生成训练/审计数据

```powershell
python .\generate_probability_samples.py --games 100 --seed 1 `
  --out 'F:\sgs2v2_research_data\probability_policy_v2.jsonl' `
  --audit-out 'F:\sgs2v2_research_data\probability_audit_v2.jsonl'
```

策略 JSONL 是行动者可见的数据。审计 JSONL 包含真值，只能用于离线拟合和评估，**不能交给正在行动的智能体**。随机合法动作是行为策略，不是正确动作标签。

### 2. 做整局分组交叉验证

```powershell
python .\evaluate_probability_calibration.py `
  --policy 'F:\sgs2v2_research_data\probability_policy_v2.jsonl' `
  --audit 'F:\sgs2v2_research_data\probability_audit_v2.jsonl' `
  --folds 5 --split-seed 2026 `
  --report-out .\generated_data\probability_calibration_5fold_2026.json
```

评估按整局分折，避免同一局的相邻决策落入训练和测试两边。报告中的交叉验证结果用于评价**校准流程**；不能用下面全量数据拟合出的模型在训练数据上的分数冒充测试成绩。

### 3. 拟合供后续推断使用的校准器

```powershell
python .\fit_probability_calibrator.py `
  --policy 'F:\sgs2v2_research_data\probability_policy_v2.jsonl' `
  --audit 'F:\sgs2v2_research_data\probability_audit_v2.jsonl' `
  --out .\generated_data\probability_calibrator_v1.json
```

这个文件是基于全部 100 局拟合的最终校准器，供之后的推断演示使用；本身不是独立评估结果。

### 4. 在程序中调用

```python
from sgs2v2.inference.probability_inference import estimate_hand_beliefs, load_calibrator

# 示例：当前玩家视角下，未知牌池共 20 张，其中有 4 张【闪】、2 张【桃】；
# 目标对手有 3 张手牌。这里的数值仅作调用示例。
calibrator = load_calibrator("generated_data/probability_calibrator_v1.json")
beliefs = estimate_hand_beliefs(
    unseen_counts={"dodge": 4, "peach": 2, "kill": 14},
    hand_size=3,
    calibrator=calibrator,
)
print(beliefs)  # {'dodge': ..., 'peach': ...}
```

如果 `calibrator` 不传或传 `None`，返回未校准的超几何概率。调用方应先依据自身可见状态正确构造未知牌池。

## v1 验收结果（100 局数据）

100 局共有 15,458 条行动决策记录；对手—决策样本分别为【闪】和【桃】各 26,918 条。5 折整局分组交叉验证结果：

| 目标牌 | 原始 Brier | 校准后 Brier | 训练局持牌率基线 Brier |
|---|---:|---:|---:|
| 【闪】 | 0.21836 | 0.21288 | 0.24787 |
| 【桃】 | 0.18291 | 0.18199 | 0.21541 |

Brier 越低越好。校准改善在【闪】上稳定；【桃】的改善很小。详细折次、Log Loss、校准区间和整局重采样区间见 `generated_data/probability_calibration_5fold_2026.json`。

## 文件

- `probability_inference.py`：推断 API 与校准器加载/应用。
- `fit_probability_calibrator.py`：用策略数据和审计标签拟合校准器。
- `evaluate_probability_calibration.py`：整局分组交叉验证与评估。
- `generate_probability_samples.py`：生成策略数据与独立审计标签。
- `test_probability_inference.py`：推断 API 的单元测试。
- `generated_data/probability_calibrator_v1.json`：本次 100 局拟合出的校准参数。
- `generated_data/probability_calibration_5fold_2026.json`：交叉验证报告。
