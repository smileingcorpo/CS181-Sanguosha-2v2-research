# 概率推断基线 v2：追踪私人已知手牌

## v2 的边界

v2 在 v1 的未知牌池估计上，增加一项信息状态：**当前行动者能够确定某些非自己玩家手里持有哪些牌**。它仍只估计对手至少持有一张【闪】或【桃】的概率，不负责判断出牌动作好坏，也不把随机动作当作正确标签。

## 规则事件与追踪方式

模拟器在不暴露完整手牌的前提下记录两类事件：

- `card_played`：公开记录谁打出哪种牌，以便从该玩家的已知手牌清单中移除一张。
- `steal_attempt`：公开记录【顺手牵羊】目标及选择的是手牌还是装备，但随机拿到的手牌牌面仍只通过原有的私有 `stolen_hand` 事件给行动者和目标可见。

推断器把当前行动者实际可见的历史日志重放成“保证仍在某座位手中”的已知牌计数：

- 行动者是被拿牌的目标时，能知道具体失去哪张牌，并知道该牌现在被谁持有（如果对方不是自己）。
- 行动者是拿牌者时，所得牌进入自己的手牌；这不是对手隐藏手牌，不会作为对手已知牌重复计算。
- 若行动者既不是拿牌者也不是目标，只知道目标有一张随机手牌被拿走，就保守地清空对目标手牌的牌面确定性，避免继续使用可能已失效的知识。
- 已知牌后来被公开打出、弃置、拆除或玩家死亡公开时，相应知识会被移除。

基于这些已知牌，推断先从未知池中扣掉所有其他玩家手里已确定的牌；对目标玩家已知的目标牌，概率直接为 1；剩余未知手牌槽再用超几何公式估计。知道队友手里某张牌也有用：它能从未知池中扣除，即使队友不是本次要预测的目标。

## 数据和信息隔离

使用全新种子 **20001–20500** 生成 500 局数据：

- `F:\sgs2v2_research_data\probability_policy_v3.jsonl`
- `F:\sgs2v2_research_data\probability_audit_v3.jsonl`

策略文件只包含行动者可见的观测、从可见日志计算出的 `known_cards_by_seat` 和概率，不包含完整日志或其他玩家的实际手牌。审计文件只供离线核对。500 局共 73,799 条决策记录；审计标签逐条对应。核验得到 3,495 个已知手牌副本记录，均能在对应真实手牌中找到；没有发现已知牌伪阳性、牌池计数超限或观测泄漏。

## 评估结果

以同一批 500 局做 5 折**整局分组**交叉验证；每折在 400 局拟合，在独立的 100 局测试。比较原 v1 超几何估计、在本批数据上训练的 v1 Platt 校准、加入私人已知牌后的原始估计及其 Platt 校准。Brier 与 Log Loss 越低越好。

| 目标牌 | 同批数据 v1 Platt Brier | v2 已知牌 + Platt Brier | v1 Platt Log Loss | v2 Log Loss |
|---|---:|---:|---:|---:|
| 【闪】 | 0.21606 | **0.21393** | 0.61516 | **0.60874** |
| 【桃】 | 0.18271 | **0.18123** | 0.53585 | **0.53178** |

相对同批数据 v1 Platt，v2 的整局平均 Brier 差（v2 减 v1）为：

- 【闪】：−0.00218，95% 整局 bootstrap 区间 **[−0.00251, −0.00188]**。
- 【桃】：−0.00148，95% 整局 bootstrap 区间 **[−0.00189, −0.00111]**。

结果支持在当前模拟器和随机策略数据分布上保留该改进。私人已知牌并非每个样本都有：500 局中有 3,421 个“对手—决策”样本具备至少一张精确已知牌。因此总体提升较小，但整局交叉验证中两种牌的 Brier 和 Log Loss 都改善了。它验证的是持牌概率，不代表策略胜率提升。

详细折次、指标和 bootstrap 结果见 `generated_data\probability_known_card_v3_5fold.json`。

## 调用 API

```python
from sgs2v2.inference.probability_inference import (
    estimate_hand_beliefs_with_knowledge,
    load_calibrator,
)
from sgs2v2.inference.private_card_knowledge import known_cards_by_seat

# obs 必须来自当前行动者自己的 observe(seat)，不能传 full_state。
known = known_cards_by_seat(obs["log"], viewer=obs["viewer"])
hand_sizes = {
    p["seat"]: p["hand_count"]
    for p in obs["players"]
    if p["alive"] and p["seat"] != obs["viewer"]
}
# unseen_counts 由当前行动者自己的手牌、公开弃牌/装备/结算牌计算，
# 并扣除当前已知对手/队友手牌时，需遵守 probability_inference 的接口约定。
model = load_calibrator("generated_data/probability_calibrator_v2.json")
beliefs = estimate_hand_beliefs_with_knowledge(
    unseen_counts=unseen_counts,
    hand_sizes=hand_sizes,
    known_by_seat=known,
    target_seats=tuple(opponent_seats),
    calibrator=model,
)
```

全 500 局拟合的参数文件是 `generated_data\probability_calibrator_v2.json`。它供推断调用，不是独立评估；评估结果应以交叉验证报告为准。参数拟合脚本：

```powershell
python .\fit_probability_calibrator_v2.py `
  --policy 'F:\sgs2v2_research_data\probability_policy_v3.jsonl' `
  --audit 'F:\sgs2v2_research_data\probability_audit_v3.jsonl' `
  --out .\generated_data\probability_calibrator_v2.json
```

重生成数据和评估的脚本分别为 `generate_probability_samples_v3.py`、`evaluate_known_card_probability.py`。

## 限制

- 追踪的是从可见事件推导出的确定牌，不追踪“可能持有”或更广义的概率信念。
- 隐藏随机转移使来源目标以外的观察者失去目标当前手牌的精确确定性；当前采用清空该目标已知牌面的保守处理，会牺牲一部分可用信息，但避免虚假确定性。
- 校准器来自固定简化规则与随机合法策略。面对不同牌组、规则、行为策略或更强对手，必须重新生成数据并评估。
- 审计标签绝不可进入实战策略输入。v2 不应被描述成具有胜率优势的智能体，只是经过离线验证的概率特征模块。
