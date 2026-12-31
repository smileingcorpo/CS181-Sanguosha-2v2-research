# 修正版 v0.3 四方法正式循环赛

## 参赛版本

| 路线 | 固定参赛版本 |
|---|---|
| 概率推断 + 对抗搜索 | `MAPMinimaxAgent`：从可见信息求一个联合 MAP 手牌局面，在该局面上做深度 2 的阵营 Minimax；叶子用 `material_judgment`，包括判定区和实际手牌张数。 |
| MCTS | 增强信息集 MCTS：演绎约束采样、规则续局、先验排序和判定区评分；每次非强制决策 4096 个引擎步，推演上限 24，沿用四设备决赛预案。 |
| MAPPO | 目标感知版，种子 11、22、33 的 `actor_best_validation.pt`；不再重新选模。 |
| 参考 VDMA | 本地导入的 `vdma_core`，种子 11、22、33 的 `actor_best.pt`；使用设备端验证集选出的三个模型。 |

## 比赛与汇总

- 四种方法全组合，共六组；每组 500 个全新的牌局种子（114000000–114000499），同种子换阵营两局，**每组 1,000 局，共 6,000 局**。每组完全结束前不把它当作正式结论。
- 学习模型按牌局种子轮换训练种子，同一个配对不换模型。每组对应 167、167、166 个换边配对；MAPPO 和 VDMA 正面对局按同号训练种子匹配。
- 所有比赛统一修正版 v0.3、座次、牌堆和动作合法性；真实对局不允许读取别人的手牌。搜索代理只用可见信息生成模拟局面。这是所列配置的强度对比，不是等耗时对比，也不代表各路线的所有实现。
- 胜、平、负和以平局计半分的得分率分开报告。95% 配对区间以换边配对为单位，反映这批已固定模型对牌局种子的波动，不估计重新训练的波动。单组区间不作六组同时显著性的保证。
- 先用不同种子做六组、每组 6 局的完整预检，预检不入表；正式阶段优先完成三组不含 MCTS 的比赛。只保留旧九组 VDMA 实验已经启动的首批，取消其未启动的扩样；旧实验不混入这次结果。

目录：`generated_data/repaired_v03_parallel_59af422/four_method_1000_each/`。后台入口 `launch.py`；`queue_status.json` 显示预检、等待原比赛释放 CPU 或正式比赛阶段。逐配对写入 `matches/pairs/`，每组完赛后写 `matches/completed_matchups/`，全部完赛后写 `matches/summary.json` 和 `matches/REPORT.md`。正式评测在固定的 `source_snapshot/` 中执行。

源码入口（续跑原目录请使用队列日志中的原命令与快照）：

```powershell
python -u -B -m experiments.evaluation.v03_vdma_roundrobin --four-method --pairs 500 --seed 114000000 --workers 4 --vdma-dir generated_data/repaired_v03_parallel_59af422/device_04_vdma --mappo-dir generated_data/v03_mappo_target_context/training --out generated_data/repaired_v03_parallel_59af422/four_method_1000_each/matches
```

## 固定规则基线：补齐第五个参赛方法

固定规则使用 `sgs2v2/agents/baselines/fixed.py` 中的 `FixedRuleAgent`，不重新调参。它与上述四种方法分别进行 500 个换边配对、每组 1,000 局，新增 4,000 局。和原六组合计为五种方法的完整循环赛（10 组、10,000 局）。

正式扩展完全复用原 500 个牌局种子、训练种子轮换和搜索预算。启动时会验证原赛清单中的模型与引擎哈希、规则、搜索参数和种子，只有评测调度入口为了增加四组而更改。扩展预检使用另外的种子，不计入正式结果。新增输出在原目录下的 `fixed_rule_extension/`，`queue_status.json` 显示进度；`matches/REPORT.md` 和 `matches/summary.json` 给出四组完整结果，胜率以各参赛方法一侧为准。原六组逐局记录与汇总不改写。
