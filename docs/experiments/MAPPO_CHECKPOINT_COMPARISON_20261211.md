# MAPPO 训练阶段比较（2026-12-11）

本次比较回答两个问题：继续增加训练决策数能否提高胜率；在本机、当前配置下，采样与网络更新分别花费多少时间。它不把预算完成、损失下降或验证胜率暂时平稳当作收敛证明。

## 比较协议

- 原始实验：`generated_data/mappo_research_20261211/`。保持原始结果和冻结源码不变。
- 两种 Critic 信息设置：`centralized` 与 `local`；每种训练种子为 11、22、33。Actor、对手、网络规模、奖励和优化参数沿用各自的原始配置。
- 目标训练阶段：10万、20万、40万、60万、100万次我方实际决策。每次更新含1024次决策，因此实际检查点为100352、200704、400384、600064、1000448。
- 每个模型对阵冻结的默认 `HeuristicAgent`，使用250个新的种子，每个种子交换两种阵营各打一局，即500局。共30个模型、15000局。
- 对局种子为98012300至98012549，区别于原训练、原验证及原终局测试。所有模型共享这些测试种子，贪心选择合法动作。胜记1，负和平记0。
- 此数据用于比较训练预算；若据此选取预算或模型，后续最终盲测应另用未使用的种子。

## 为什么需要重现中间模型

核查发现，旧训练程序反复覆盖 `latest.pt` 和 `actor_latest.pt`，没有保存中间模型。旧的验证曲线可以查看，但不能从胜率数字恢复当时的网络权重。

本次使用冻结源码、原配置和原种子，从头重现到600064次决策，补存四个阶段的 Actor。每次更新均逐字段、严格比较原日志中的全部数值指标、完成对局数与累计训练胜率，唯一排除的字段是墙钟耗时；不一致即报错停止。1000448阶段直接复制已完成原实验的最终 Actor。

这是原实验的确定性重现，不计作新的独立训练种子。小规模验证同时检查了所有数值指标以及终点 Actor 权重完全相同。实际大规模重现的中间模型缺少原权重可供直接逐元素比较，因此报告明确保留其“重现”来源。

每个阶段保存可部署 Actor、来源及哈希、计时快照；另存完整重现状态以支持断点续跑。每局测试结果单独记录在JSONL中，恢复时跳过已完成的局，不重复计数。原实验未结束的种子22会等待原最终模型完成后再测该终点。

## 统计和判读

- 每种 Critic 的曲线取三个训练种子的平均胜率，单独保留每个种子的结果。
- 置信区间同时重采样训练种子和对局种子；交换阵营的两局始终作为一个配对单位。
- 晚期与早期的胜率差，先按相同训练种子、相同对局种子逐项相减，再计算区间，避免把两批相关结果当作独立样本。
- 仅有三个训练种子，跨种子的区间仍不稳健。差值区间包含0只能表示证据不足，不能证明两个预算等效，也不能证明策略收敛。
- 曲线中可见的稳定只能称为当前对手与测试分布上的性能平台；不能据此断言对任意对手最优。

## 计时

重现程序分别记录对局采样、PPO网络更新、检查点写入和独立评估的时间。绘图中的训练时间仅为采样加更新，不含评估和文件写入。所有运行采用CPU、每个worker一个Torch线程，最多六组并行；原种子22的恢复训练可能同时运行。计时反映本次并行负载，不能当作独占机器或GPU吞吐。

本次只重现到60万次决策，因此100万阶段没有补测的纯训练耗时；该点使用原最终模型的胜率，不对其纯训练时间作外推。原训练日志中的总耗时继续保留，不能从旧总耗时精确反推出各项耗时。

## 文件与执行

- 实现：`experiments/training/checkpoint_comparison.py`。
- 对照原算法：原目录的 `source_snapshot/experiments/training/train_mappo.py` 和 `rollouts.py`。
- 实际执行冻结副本：`generated_data/mappo_checkpoint_comparison_20261211/frozen_comparison_driver.py`。
- 启动、参数与进度：该输出目录的 `launch.json`、`config.json`、`summary.json`、`REPORT.md`。
- 曲线：`checkpoint_comparison.png` 和 `checkpoint_comparison.pdf`，运行中按已完成模型更新。
- 每个模型的500局明细：`<run>/evaluations/<steps>/games.jsonl`。
- 重现核查：`<run>/replay_metrics.jsonl`、`status.json` 和各Actor旁的来源JSON。

执行命令（当前已有后台实例，请勿重复启动）：

```powershell
python -B -u generated_data/mappo_checkpoint_comparison_20261211/frozen_comparison_driver.py --reference generated_data/mappo_research_20261211 --out generated_data/mappo_checkpoint_comparison_20261211 --workers 6 --pairs 250 --milestones 100000 200000 400000 600000
```

中断后可用同一命令恢复；启动前应核实旧控制器和worker已经退出，并核对残留锁文件的PID。不要在进程仍运行时移除锁文件。

## 防止再次丢失阶段模型

当前工作区的 `train_mappo.py` 已改为在每次验证和训练退出时额外写入带决策数的 `actor_step_XXXXXXXXX.pt`。保留 `latest.pt` 用于续训，`actor_latest.pt` 用于部署；带阶段编号的Actor用于后续比较。当前仍运行的旧实验使用冻结源码，其文件与算法不受此修改影响。

本次相关16项测试通过，包括确定性续训、阶段Actor保留、精确重现、恢复时不重复对局、配对数据完整性和文件写入重试。
Full regression: `python -B -m unittest discover -s tests -v` - 79 tests passed (67.518 s). All six original frozen-source manifests were verified unchanged.
