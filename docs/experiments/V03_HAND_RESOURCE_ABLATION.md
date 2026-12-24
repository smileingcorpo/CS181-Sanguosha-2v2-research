# v0.3：手牌按牌型与按张数评分的对照

## 修复前复现、修复范围

1. **「杀」的救援收益。** 一血目标确定有闪，仅把桃的持有概率从 0 改为 1，旧评分从约 0.442 升至 0.752。修复后「消耗对方的桃」与命中伤害、击杀收益一样，只在命中分支计入。同一反例的分差由约 **+0.310** 改为 **−0.196**。战术调参版共用公式，保留自己的响应倾向参数。这并未把闪与桃的相关性建模，也不证明胜率一定提高。
2. **实体手牌重建。** 旧采样把历史已知牌放在匿名牌前面。修复后用可见日志中的获得、摸牌、失牌事件重建时间位置，保留已知牌的先后，对未知幸存牌的位置做随机近似，不读取真实手牌顺序。验证了同一旧武器与新武器都被抽中时，模拟和真实局面均先装备旧牌；也验证了已知牌后再摸牌、两次公开获得之间夹匿名牌的情况。另跑 24 局、2,443 个决策，抽查 199 个重建世界中 267 个有已知牌的手牌，牌量和可确定的已知牌顺序均通过。该近似不尝试还原整条隐藏出牌或获得轨迹。
3. **学习评测换边校验。** 同一牌局种子的重复阵营现在直接报错；续跑检查外层对阵、每行种子、两个阵营和胜负计分。单边临时结果不生成完整配对区间。只读复核本机两批历史学习实验，共 4,238 个可读配对通过阵营、种子和计分检查；未改写旧数据。
4. **无牌时的判定。** 延迟锦囊即时生效概率改为 `1 − P(无牌可判) − P(判定通过花色)`，覆盖实体牌原版与两个调参版本。在牌堆弃牌堆都空时，乐和兵粮即时跳阶段收益均为 0，仍扣用牌成本。这不是说未来无法再次判定。
5. **Hand-resource scoring keeps both definitions.** These 800 games ran on the local pre-merge branch: `material` and `tactical_judgment` were distinct-kind scoring; `*_count` scored every copy. After merging the remote update, canonical `material`, `tactical`, `material_judgment`, and `tactical_judgment` score by count; `*_type` aliases preserve the legacy one-per-kind version. All other terms remain identical. The table below is from the saved per-game records and source snapshot, not a rerun after merge. Regression tests cover one versus three Kills under all three rulesets.

手牌项可写成：牌型版 $H_{type}=\sum_c w_c\,\mathbf{1}[n_c>0]$；张数版 $H_{count}=\sum_c w_c\,n_c$。例如三张【杀】在这两种手牌项里分别是 $0.6$ 和 $1.8$，不是整个局面的最终分数。

This run used these evaluator names: `material`/`tactical_judgment` mean the then-current distinct-kind variants; `material_count`/`tactical_judgment_count` mean count variants. With merged source, rerun as `material_type` vs `material` and `tactical_judgment_type` vs `tactical_judgment`. The summary retains original names and is not relabeled as a merged-code run.

## 比赛设计

同一个 v0.3 Minimax（深度 2、每决策抽 2 个隐藏世界）对纯固定规则，比较基础资源评分和带判定的战术评分各自的牌型版与张数版。四组共用 `136100000–136100099` 的 100 个种子，每个种子交换阵营各打一局，共 800 局。组间共享牌局和策略种子的安排，实际决策一旦不同，后续状态不必相同。赢／负／平分开记；同一个叶子评分家族内，以换边种子为整块对胜率差做配对自助抽样。该轮不做两版本直接交手、不改变搜索深度，也不使用旧引擎数据。

从仓库根目录运行（首次使用空输出目录）：

```powershell
python -B -u -m experiments.evaluation.expanded_search_study --out generated_data/v03_hand_resource_ablation --ruleset v0.3 --pairs 100 --seed 136100000 --depths 2 --evaluators material material_count tactical_judgment tactical_judgment_count --opponents fixed --samples 2 --workers 6
```

逐对结果、源码快照、汇总、图和审计在输出目录。`hand_resource_differences.json` 给出同深度、同对手的成对胜率差。

## 实测结果

| 同一搜索的叶子评分 | 按牌型：胜／负／平（胜率） | 按张数：胜／负／平（胜率） | 胜率差：张数减牌型（配对 95% 区间） |
|---|---:|---:|---:|
| 基础资源 `material` | 64／136／0（32.0%） | 70／130／0（35.0%） | +3.0 个百分点（−4.5 至 +10.5） |
| 带判定区的战术评分 `tactical_judgment` | 70／130／0（35.0%） | 59／141／0（29.5%） | −5.5 个百分点（−13.0 至 +2.0） |

在相同种子和阵营上，基础评分的张数版有 32 局从负转胜、26 局从胜转负；带判定战术评分的张数版分别是 27 局和 38 局。两个区间均跨零，不能说张数版一定更好或更差，也不能说计数和判定区有已证实的交互。四组都未打过固定规则的 50% 基准线。

另用 8 个独立种子（`136300000–136300007`）的固定规则镜像对局，在每四个决策抽取的多选项出牌点，同观测、同采样种子各算一次。147 个局面里，按张数后基础评分改选 15 次，带判定的战术评分改选 12 次。这里只测是否改招，不把那些改招当成胜率提升。明细在 `action_diagnostic.json`。

评测完成 400 个种子对（800 局，约 10 分钟），运行审计通过；全量 `python -B -m unittest discover -s tests -q` **307 项通过**。保留两种评分，暂不更换默认值。后续若扩大验证，优先用新种子测不同搜索深度，并在同一深度内分别对照两种计法。
