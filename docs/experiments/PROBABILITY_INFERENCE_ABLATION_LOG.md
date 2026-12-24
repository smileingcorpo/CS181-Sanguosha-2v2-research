# 概率推断与评分参数消融日志（2026-12-08）

## 目的与方案

把出牌评分公式和未知手牌推断拆开比较，避免将“概率推断的收益”与“调参的收益”混为一谈。采用2×2因子组合：

| 策略名 | 评分参数 | 手牌信息模式 |
|---|---|---|
| `default_prior_only` | `AgentParams()` 默认值 | 只按全牌堆组成和手牌张数算固定先验，不根据当前弃牌、已知牌历史或目标特定信息更新；威胁加分关闭，随机拿手牌按全牌堆平均价值估计 |
| `default_full` | 同一组默认值 | 按当前可见牌耗竭、可见历史及行动者已知牌条件化的未校准概率 |
| `mixed_fast_prior_only` | 默认值仅改 `kill_damage=2.6, low_hp_bonus=3.4, draw_card_value=1.7, hand_disruption=1.1` | 固定先验 |
| `mixed_fast_full` | 与上一行完全相同 | 完整可见信息条件化概率 |

说明：`prior_only` 不是数学上“完全不用概率”，而是**不使用对局过程中的信息更新概率**，作为“没有局面特定推断”的控制组。对比重点是完整推断相对固定先验有没有收益。

四种策略两两对战，共6组；每组50个种子，每个种子交换阵营各打一局，即每组100局、总计600局。每场双方同一策略的两位队友共享参数和推断模式，各自只读自己的观察。没有校准器、训练或搜索；胜1、平0.5、负0。报告按配对种子bootstrap 3000次给出95%区间。

## 结果（每组100局）

区间列是第一列策略的平均得分率区间；本次无平局，得分率等于胜率。

| 对战 | 第一列胜/负 | 第一列胜率（95%配对区间） | 解释 |
|---|---:|---:|---|
| `default_prior_only` vs `default_full` | 51 / 49 | 51%（46%–56%） | 默认评分下，未见完整推断优势；差异不确定 |
| `mixed_fast_prior_only` vs `mixed_fast_full` | 48 / 52 | 48%（45%–50%） | mixed_fast下，完整推断略占优；幅度小，区间接近无差异 |
| `default_prior_only` vs `mixed_fast_prior_only` | 51 / 49 | 51%（48%–55%） | 固定先验下，默认参数与mixed_fast无明确差异 |
| `default_full` vs `mixed_fast_full` | 49 / 51 | 49%（45%–52%） | 完整推断下，两套评分参数无明确差异 |
| `default_prior_only` vs `mixed_fast_full` | 49 / 51 | 49%（44%–53%） | 跨因素对比，不单独用于归因 |
| `default_full` vs `mixed_fast_prior_only` | 51 / 49 | 51%（46%–56%） | 跨因素对比，不单独用于归因 |

## 初步结论

1. 在这批100局对局里，**没有证据显示完整概率推断稳定提高胜率**：默认评分时接近五五开；mixed_fast时完整推断略好，但样本区间仍不足以作强结论。
2. **`mixed_fast` 参数组也没有显示稳定优于默认参数**。这与既有独立验证“未证实调参稳定提升”的结果方向一致。
3. 这是四名规则型智能体之间的自博弈式对照，估计的是相对胜负，不是对随机玩家或其他外部策略的绝对胜率。100局/组适合初步比较，细小差异需要更多种子和多对手复验。
4. 当前推断和评分公式均是手工构造；完整模式的概率校准误差、固定的“持有即响应0.92”假设、评分常数未调优，都可能影响效应。此实验只比较整体开关效果，没有定位具体哪一条概率特征有用。

## 代码与执行记录

- 推断开关：`sgs2v2/agents/probability/agent.py`，新增 `HeuristicAgent(..., inference_mode="full" | "prior_only")`；默认仍是 `full`，旧调用方式兼容。
- 评测脚本：`experiments/evaluation/ablate_probability_inference.py`；逐场写入检查点，可用 `--resume` 续跑。
- 新增测试：`tests/evaluation/test_probability_inference_ablation.py`；验证固定先验不随公开弃牌/历史改变、策略仍输出合法动作、未知模式报错。
- 数据：`generated_data/probability_inference_ablation_20261208.json`（600条逐局结果、策略配置、种子、耗时、配对汇总和源代码哈希）。
- 命令：`python -m experiments.evaluation.ablate_probability_inference --games-per-side 50 --seed 910000 --out generated_data/probability_inference_ablation_20261208.json`。
- 执行中首次在第3组对战时遇到 Windows 文件替换权限错误；当时已完成的217局检查点保留。修改为直接写检查点并增加 `--resume` 后，从已有数据续跑，最终600局全部完成，没有重复已记录局次。初次脚本版本哈希记录在JSON的 `source_sha256`；续跑版本哈希记录在 `execution_segments`。
- 验证：`python -m unittest discover -s tests -v`，42项通过。
