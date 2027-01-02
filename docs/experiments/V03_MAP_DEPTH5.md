# 修正版 v0.3：同一 MAP 推断下的深度 2 与深度 5

固定使用一个联合 MAP 手牌局面、`material_judgment` 叶子评分、同一引擎和同一组种子，只改对抗搜索展开的决策层数。不是等时间预算测试，也不预设深度 5 是最优深度。搜索不读取真实隐藏牌；深度按出牌、响应等决策节点计。

- 两种深度分别对固定规则与 MAP＋直接打分：四组各 100 个种子，每个种子交换阵营打两局，合计 800 局。主指标是对同一个对手时深 5 减深 2 的胜率差，以共同的换边种子对计算配对区间。另记候选策略每个非强制决策的 CPU 耗时和搜索边数。
- 预检 16 局，种子 `869500000` 起，保存在 `generated_data/v03_map_depth5_preflight/`，不并入正式统计。
- 正式试验用 `869600000` 起的牌局，输出 `generated_data/v03_map_depth5/`。每局存档；`summary.json` 显示完成数与分组胜率，`depth_results.json` 给出配对差和计算成本。冻结源码和实际命令分别在 `source_snapshot/` 和 `launch.json`。

```powershell
python -u -B -m experiments.evaluation.v03_map_depth_study --out generated_data/v03_map_depth5 --pairs 100 --seed 869600000 --depths 2 5 --workers 6
```

中断后使用原快照、相同参数加 `--resume`；处理残留 `runner.lock` 前先确认原进程已退出。深度 5 的表现不能代替深度 3、4、6、7 的验证；若后续选新巡回赛代表，应另用独立牌局检验。


## 主要对照：深度 5 对固定规则、对 MAP＋固定规则续局

主要报告 `map_minimax_d5_vs_fixed` 和 `map_minimax_d5_vs_map_fixed_h64`。后者是每个根动作在同一个 MAP 局面里用固定规则续打最多 64 个决策再评分，**不是** `map_heuristic`（MAP＋直接打分）。第二场沿用第一场的 100 个牌局种子和换边安排，在独立目录 `generated_data/v03_map_depth5_vs_map_fixed/` 追加 200 局，只更换评测入口的对手选项，不更换引擎或智能体源码。单对预检在 `generated_data/v03_map_depth5_vs_map_fixed_preflight/`，不纳入正式统计。原队列里的浅层和直接打分分组仅为补充。

```powershell
python -u -B -m experiments.evaluation.v03_map_depth_study --out generated_data/v03_map_depth5_vs_map_fixed --pairs 100 --seed 869600000 --depths 5 --opponents map_fixed_h64 --workers 4
```
