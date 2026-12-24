# 三国杀 2v2 简化版实验图表索引（2026-12-10）

本目录收录截至 2026-12-10 的 23 组已完成实验图表，均提供 PNG（文档展示）、SVG（矢量编辑）与 PDF（论文排版）三种格式。

## 图表清单

所有图表均由 `generated_data/` 中已有 JSON 结果直接渲染，不重新运行对局：

| 图表 | 内容 | 数据来源 |
|---|---|---|
| [01_probability_evidence.png](01_probability_evidence.png) · [SVG](01_probability_evidence.svg) · [PDF](01_probability_evidence.pdf) | 概率信息来源对战（牌堆先验 / 当前状态 / 状态＋历史） | `probability_prior_evidence_experiment_20261208.json` |
| [02_inference_ablation.png](02_inference_ablation.png) · [SVG](02_inference_ablation.svg) · [PDF](02_inference_ablation.pdf) | 推断与参数消融 | `probability_inference_ablation_20261208.json` |
| [03_scoring_ablation.png](03_scoring_ablation.png) · [SVG](03_scoring_ablation.svg) · [PDF](03_scoring_ablation.pdf) | 评分与信息来源消融 | `scoring_inference_ablation_20261208.json` |
| [04_card_brier_random_cv.png](04_card_brier_random_cv.png) · [SVG](04_card_brier_random_cv.svg) · [PDF](04_card_brier_random_cv.pdf) | 随机策略数据 · 全牌 5 折交叉验证 Brier 对比 | `all_card_belief_5fold.json` |
| [05_card_brier_agent_cv.png](05_card_brier_agent_cv.png) · [SVG](05_card_brier_agent_cv.svg) · [PDF](05_card_brier_agent_cv.pdf) | 智能体策略数据 · 全牌 5 折交叉验证（200 局） | `all_card_agent_policy_train_cv.json` |
| [06_card_brier_policy_holdout.png](06_card_brier_policy_holdout.png) · [SVG](06_card_brier_policy_holdout.svg) · [PDF](06_card_brier_policy_holdout.pdf) | 智能体策略留出集 Brier 对比（200 局） | `agent_calibrator_holdout.json` |
| [07_card_brier_domain_holdout.png](07_card_brier_domain_holdout.png) · [SVG](07_card_brier_domain_holdout.svg) · [PDF](07_card_brier_domain_holdout.pdf) | 独立策略域留出集 Brier 对比（200 局） | `agent_calibrator_domain_holdout.json` |
| [08_context_probability.png](08_context_probability.png) · [SVG](08_context_probability.svg) · [PDF](08_context_probability.pdf) | 状态特征校准 · 5 折交叉验证（100 局） | `probability_contextual_v2_5fold.json` |
| [09_known_probability.png](09_known_probability.png) · [SVG](09_known_probability.svg) · [PDF](09_known_probability.pdf) | 已知手牌信息条件化 · 5 折交叉验证（500 局） | `probability_known_card_v3_5fold.json` |
| [10_round_robin.png](10_round_robin.png) · [SVG](10_round_robin.svg) · [PDF](10_round_robin.pdf) | 六种早期规则策略循环赛热力图（每组 300 局） | `round_robin_longrun.json` |
| [11_search_depth_and_time.png](11_search_depth_and_time.png) · [SVG](11_search_depth_and_time.svg) · [PDF](11_search_depth_and_time.pdf) | 搜索深度与决策耗时曲线（material 评分，每组 306 局） | `search_tree_longrun_20261209/aligned_summary.json` |
| [12_rollout_pilot.png](12_rollout_pilot.png) · [SVG](12_rollout_pilot.svg) · [PDF](12_rollout_pilot.pdf) | 概率推断＋完整随机推演探索性测试（每组 20 局） | `belief_rollout_vs_balanced_20261208.json`、`belief_rollout_vs_random_20261208.json` |
| [13_heuristic_validation.png](13_heuristic_validation.png) · [SVG](13_heuristic_validation.svg) · [PDF](13_heuristic_validation.pdf) | 启发式参数留出种子验证（每组 200 局） | `heuristic_tuning_symmetric_validation.json` |
| [14_calibration_policy.png](14_calibration_policy.png) · [SVG](14_calibration_policy.svg) · [PDF](14_calibration_policy.pdf) | 概率校准对出牌得分率的影响（每组 300 局） | `calibration_policy_ablation.json` |
| [15_calibration_reliability.png](15_calibration_reliability.png) · [SVG](15_calibration_reliability.svg) · [PDF](15_calibration_reliability.pdf) | 概率校准可靠性曲线（留出 20 局） | `probability_calibration_holdout_2026.json` |
| [16_threat_tuning.png](16_threat_tuning.png) · [SVG](16_threat_tuning.svg) · [PDF](16_threat_tuning.pdf) | 威胁加分系数调参曲线（每对手 60 局） | `threat_bonus_tuning.json`、`threat_bonus_tuning_wide.json` |
| [17_threat_validation.png](17_threat_validation.png) · [SVG](17_threat_validation.svg) · [PDF](17_threat_validation.pdf) | 威胁加分系数留出验证（每组 200 局） | `threat_bonus_validation.json`、`threat_bonus_validation_wide.json` |
| [18_scoring_audit.png](18_scoring_audit.png) · [SVG](18_scoring_audit.svg) · [PDF](18_scoring_audit.pdf) | 评分改动回放审计（行动序列与终局变化） | `scoring_comparison_audit_20261209.json` |
| [19_heuristic_benchmarks.png](19_heuristic_benchmarks.png) · [SVG](19_heuristic_benchmarks.svg) · [PDF](19_heuristic_benchmarks.pdf) | 固定评分智能体基准对战（随机 / 均衡 / 进攻 / 防守） | `agent_benchmark_*_150.json`、`agent_benchmark_random_500.json` |
| [20_heuristic_early_validation.png](20_heuristic_early_validation.png) · [SVG](20_heuristic_early_validation.svg) · [PDF](20_heuristic_early_validation.pdf) | 早期启发式参数留出验证（每组 200 局） | `heuristic_tuning_validation.json` |
| [21_search_positions.png](21_search_positions.png) · [SVG](21_search_positions.svg) · [PDF](21_search_positions.pdf) | 相同局面搜索节点数与动作分歧检查（20 局面） | `search_positions_20261209.json` |
| [22_probability_v1_delta.png](22_probability_v1_delta.png) · [SVG](22_probability_v1_delta.svg) · [PDF](22_probability_v1_delta.pdf) | 基础概率校准整局平均 Brier 差（5 折，100 局） | `probability_calibration_5fold_2026.json` |
| [23_heuristic_tuning.png](23_heuristic_tuning.png) · [SVG](23_heuristic_tuning.svg) · [PDF](23_heuristic_tuning.pdf) | 启发式参数搜索适应度（调参集，非独立测试） | `heuristic_tuning_train.json`、`heuristic_tuning_symmetric_train.json` |

## 复现方式

在仓库根目录执行：

```powershell
python -B -m experiments.visualization.visualize_completed_experiments
```

该命令直接读取 `generated_data/` 中已有 JSON 文件并重新生成上述图表（依赖 `numpy` 与 `matplotlib`）。
