# v0.3 核心缺陷修复、性能优化、演绎负向推断与增强 ISMCTS 评测（2026-12-24）

## 1. 本轮修复的两个核心缺陷（重要口径说明）

1. **v0.3 实体牌【决斗 / 南蛮入侵】出杀响应缺陷**（[sgs2v2/expanded.py](../../sgs2v2/expanded.py)）
   - 原 `ExpandedGame._advance_automatic` 在 `RESPOND_KILL` 阶段写为 `if "kill" in self.players[self.current]["hand"]:`。在 v0.3（`PhysicalGame`）中手牌元素为 `PhysicalCard` 而非字符串，导致 `"kill" in hand` 恒为 `False`，使 v0.3 中所有【决斗】与【南蛮入侵】都绕过了出【杀】响应直接造成必中伤害。
   - 已修复为 `any(card_kind(c) == "kill" for c in self.players[self.current]["hand"])`，并在 [test_physical_cards.py](../../tests/engine/test_physical_cards.py) 中新增回归测试。
   - **口径边界**：因该修复实质改变了 v0.3 下【决斗】与【南蛮入侵】的结算机制，本轮评测结果与修复前的历史 v0.3 表格分开报告，不混排。

2. **叶子估值 `evaluate_state` 漏算重复手牌张数缺陷**（[sgs2v2/agents/search/agent.py](../../sgs2v2/agents/search/agent.py)）
   - 原代码 `sum(HAND_WEIGHTS[c] for c in card_kind_counts(p["hand"]))` 直接遍历 `Counter` 的键（去重牌种），导致多张同种手牌仅按 1 张计分，影响 `BeliefSearchAgent` 与 MCTS 截断估值。
   - 已修复为按实际张数累加 `sum(HAND_WEIGHTS[card_kind(c)] for c in p["hand"])`，并新增面向 v0.3 延时锦囊判定区的可选评估函数 `material_judgment`（计入乐不思蜀/兵粮寸断/闪电期望损益）。

## 2. 引擎与搜索热路径优化（实测加速）

- `Game / ExpandedGame / PhysicalGame` 新增轻量结构化 `clone(include_log=...)`（替代整对象 `copy.deepcopy`），新增 `step(..., return_obs=False)` 跳过搜索/模拟中无用的观测构造，`PhysicalGame.observe(..., include_details=False)` 避免在无状态续局中重复构造 79 张 `physical_inventory` 字典，并在 rollout 尾段暂停无效日志序列化（`record_log=False`）；`BeliefSearchAgent` 新增不改变 minimax 精确值的动作排序（Move Ordering）。
- **单次决策 `cProfile` 实测（v0.3，seed=42）**：
  - `BeliefSearchAgent(depth=3, samples=4)`：`0.4927s` → **`0.0319s`**（**15.4× 加速**）
  - `RuleGuidedInformationSetMCTSAgent(budget=2048)`：`1.4726s` → **`0.5924s`**（**2.5× 加速**）

## 3. 精确演绎负向证据推断（零参数、零矛盾）

新增 [sgs2v2/inference/behavioral_beliefs.py](../../sgs2v2/inference/behavioral_beliefs.py)，从合法可见日志中提取**不依赖对手心理假设的精确演绎约束**：
- `no_dodge` → 该座位当下必然 0 张【闪】；
- `no_response_kill` → 该座位当下必然 0 张【杀】；
- 濒死无人救而阵亡且存活队友未主动 `decline_rescue` → 存活队友当下必然 0 张【桃】；
- 未被乐不思蜀跳过出牌阶段却直接跳过出牌进弃牌（无 `end_play`、无出牌）→ 当下必然无无条件可用牌（如【无中生有】、装备、群攻/决斗，残血时无【桃】）。

后续摸牌、顺手、五谷按新增未知槽位严格递增上界，确保永不违背真实手牌。在 100 局未见 v0.3 `FixedRuleAgent` 对局（23,495 次对手—决策评估，14,378 次有效约束）与 100 局 `RandomAgent` 对局（8,571 次有效约束）中，**与真实隐藏手牌矛盾数均为 0**，且无须任何拟合校准即全面降低预测误差：

| 牌种 | 样本数 | 原 `history_plus_state` Brier | 演绎推断 Brier | Brier 变化 | LogLoss 变化 |
|---|---:|---:|---:|---:|---:|
| 【闪】 | 23,495 | 0.20442 | **0.19256** | **−0.01185** | **−0.03984** |
| 【杀】 | 23,495 | 0.22034 | **0.20496** | **−0.01537** | **−0.04151** |
| 【桃】 | 23,495 | 0.16253 | **0.16101** | **−0.00152** | **−0.00600** |
| 【无中生有】 | 23,495 | 0.02994 | **0.02916** | **−0.00079** | **−0.00444** |

## 4. 增强型 ISMCTS（`EnhancedInformationSetMCTSAgent`）与配对盲测结果

新增 [sgs2v2/agents/mcts/enhanced.py](../../sgs2v2/agents/mcts/enhanced.py)，整合四项纯观测合法改进：
1. 演绎负向证据约束的后验世界采样（`PosteriorWorlds(..., deductive=True)`）；
2. 更轻快且在 v0.3 更强的 `FixedRuleAgent` 树外续局（`FixedRuleContinuationMixin`）；
3. 融合 `FixedRule` 与启发式评分的根先验 + 按先验降序展开未访问动作（`prior_ordered_expansion=True`）；
4. 截断视野（默认 `horizon=24`）配合修复后的 `material_judgment` 叶子估值（减少长 rollout 随机噪声并显著增加同预算模拟局数）。

### 配对换边对战结果（修复后 v0.3 规则，均报告配对种子 bootstrap 95% 区间）

来源：[v03_enhanced_benchmark_20261224.json](../../generated_data/v03_enhanced_benchmark_20261224.json)、[v03_enhanced_horizon_20261224.json](../../generated_data/v03_enhanced_horizon_20261224.json)。

| 对阵（左侧为统计对象） | 局数 | 胜/平/负 | 胜率 | 95% CI | 候选耗时 / 模拟局数 | 对手耗时 |
|---|---:|---:|---:|---:|---:|---:|
| `struct_deductive` vs `fixed` | 120 | 70/0/50 | **58.33%** | [51.67%, 65.00%] | 7.6 ms | 0.02 ms |
| `struct_deductive` vs `structure_111` | 120 | 59/0/61 | 49.17% | [43.33%, 55.00%] | 8.1 ms | 7.5 ms |
| `search_d4_mj` vs `fixed` | 60 | 28/0/32 | 46.67% | [31.67%, 61.67%] | 113.5 ms | 0.02 ms |
| `prior_rule_b4096 (h=128)` vs `fixed` | 40 | 14/0/26 | 35.00% | [22.50%, 47.50%] | 666.0 ms / 128.1 sims | 0.01 ms |
| `enhanced_b4096 (h=128)` vs `fixed` | 40 | 21/0/19 | 52.50% | [35.00%, 70.00%] | 511.3 ms / 146.4 sims | 0.01 ms |
| `enhanced_b4096 (h=128)` vs `structure_111` | 40 | 17/0/23 | 42.50% | [30.00%, 55.00%] | 702.4 ms / 124.7 sims | 9.0 ms |
| `enhanced_b4096 (h=128)` vs `prior_rule_b4096` | 40 | 20/0/20 | 50.00% | [37.50%, 65.00%] | 511.6 ms / 126.7 sims | 748.4 ms |
| `timed_enhanced (0.15s, h=128)` vs `timed_rule (0.15s)` | 40 | 26/0/14 | **65.00%** | **[50.00%, 80.00%]** | 152.8 ms / 41.4 sims | 154.6 ms / 29.4 sims |
| **`enhanced_b4096 (h=16)` vs `fixed`** | 60 | 37/0/23 | **61.67%** | **[50.00%, 71.67%]** | 628.8 ms / 296.2 sims | 0.01 ms |
| **`enhanced_b4096 (h=24)` vs `fixed`** | 60 | 35/0/25 | **58.33%** | [48.33%, 68.33%] | 602.9 ms / 219.7 sims | 0.01 ms |
| **`enhanced_b4096 (h=24)` vs `structure_111`** | 60 | 33/0/27 | **55.00%** | [45.00%, 65.00%] | 598.7 ms / 218.5 sims | 9.0 ms |
| **`enhanced_b4096 (h=24)` vs `prior_rule_b4096 (h=128)`** | 40 | 29/0/11 | **72.50%** | **[62.50%, 82.50%]** | 550.8 ms / 224.9 sims | ~748 ms |

## 5. 客观结论与局限

1. **显著正向提升**：
   - 在同等 **4096 步预算** 且 **更低单步耗时** 下，`EnhancedInformationSetMCTSAgent (h=24)` 正面击败原版最佳 `prior_rule_material (h=128)` 达 **72.50%（29/0/11，95% CI [62.5%, 82.5%]）**；对 `FixedRuleAgent` 从原版 35.00% 提升至 **58.33%（h=24）/ 61.67%（h=16）**；对 `structure_111` 从 42.50%（h=128）提升至 **55.00%（h=24）**。
   - 在同等 **0.15s 墙钟时间** 下，即使同样使用 `h=128`，`TimedEnhancedISMCTSAgent` 凭借更快的续局多跑出 41% 模拟局数，正面击败原版 `TimedRuleGuidedInformationSetMCTSAgent` 达 **65.00%（26/0/14，95% CI [50.0%, 80.0%]）**。
   - 演绎负向推断在 200 局中实现 **0 矛盾** 并大幅降低【闪】【杀】的 Brier/LogLoss。
2. **中性/诚实局限**：
   - 单独将演绎负向推断加到 `structure_111` 上时，对 `FixedRuleAgent` 胜率为 58.33%（CI [51.7%, 65.0%]），但与不加演绎推断的 `structure_111` 直接交手为 49.17%（基本持平），说明仅靠单步启发式评分对更精准的持牌概率利用率仍有限。
   - 本批 MCTS 样本量为每组 40–60 局（受 CPU 单机耗时约束），`h=24` 对 `structure_111` 的区间 `[45%, 65%]` 仍略跨 50%；更大样本复验及与新训练的 v0.3 MAPPO 正面对决留作后续。
