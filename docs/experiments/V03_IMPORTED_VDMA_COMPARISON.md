# v0.3 外部 VDMA 模型对照

## 导入与口径

- 从 `E:\repaired_v03_parallel_59af422\device_04_vdma` 原样复制到项目内 `generated_data/repaired_v03_parallel_59af422/device_04_vdma/`。96 个文件逐个核对 SHA-256，没有覆盖原有实验。
- 三个训练种子为 11、22、33；均完成 1,000,192 个决策步。正式比赛使用设备端按验证集选出的 `actor_best.pt`，对应步数 1,000,192 / 800,000 / 700,160；不使用测试胜率选模型。保留了最新权重、续训检查点和训练日志。
- 导入模型是项目的 `vdma_core` 论文参考实现，不是论文作者的原版模型。核对 v0.3 引擎三模块、v3 特征编码和 VDMA 推理代码的训练时哈希（容许 CRLF/LF 差异）。同一模型的权重可共享，循环记忆按座位和对局隔离。
- 九个对手：固定规则、均衡概率策略、结构化概率策略 `structure_111`、原版 MAPPO、目标感知 MAPPO、MAP 局面 + 固定规则、MAP 局面 + 深度 2 Minimax、旧根先验 MCTS、增强 MCTS。
- 正式对照沿用上一轮同批牌局种子 112000000–112000101。每组 102 对、204 局，两边换位；三个训练种子各 34 对。两版 MCTS 沿用每次非强制决策 1024 个引擎步、推演上限 24，不是等耗时对照。
- 所有对手在同一修正版 v0.3、相同公开信息约束下对局。比较的是现有已训练模型和策略的实战表现，不是排除训练对手等差异后的算法因果比较。配对区间重采样的是牌局种子，不是训练种子。

## 执行与结果

入口 `experiments/evaluation/v03_vdma_roundrobin.py`。预检目录 `generated_data/repaired_v03_parallel_59af422/vdma_comparison_preflight/`，用另一批种子，每个对手 3 对，不计入正式统计。

正式目录 `generated_data/repaired_v03_parallel_59af422/vdma_comparison_20261230/`。`source_snapshot/` 固定执行版本；`matches/status.json` 为进度，`matches/completed_matchups/` 逐组发布完赛结果，`matches/summary.json` 为最终汇总，`matches/pairs/` 留存逐组换边记录。重跑同一指令会读取已完成配对；中断后若遗留锁，应先确认 PID 已退出。

从项目根目录复现（启动使用上述目录内代码快照，下面的源码入口仅在哈希一致时可续跑原目录）：

```powershell
python -u -B -m experiments.evaluation.v03_vdma_roundrobin --vdma-dir generated_data/repaired_v03_parallel_59af422/device_04_vdma --mappo-dir generated_data/v03_mappo_target_context/training --out generated_data/repaired_v03_parallel_59af422/vdma_comparison_20261230/matches --seed 112000000 --pairs 102 --workers 2
```
