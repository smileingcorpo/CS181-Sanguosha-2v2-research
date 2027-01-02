# CS181 三国杀 2v2 不完全信息博弈 AI 研究

本项目构建了从简化到实体牌判定的三代自定义 2v2 三国杀研究环境（**v0.1 / v0.2 / v0.3**，不含武将技能），并在严格信息隔离边界下系统对比了四大决策范式：**概率推断与结构化规则、限深确定化对抗搜索（Alpha-Beta Minimax）、信息集蒙特卡洛树搜索（ISMCTS）、以及多智能体强化学习（MAPPO / 论文启发 VDMA）**。

> 完整的逐版本算法源码索引与历次全部测试胜率详表见独立归档文档：[**ALGORITHMS_README.md**](ALGORITHMS_README.md)。
> 2026-12-24 回归核查与不变量审计见：[**IMPLEMENTATION_AUDIT.md**](docs/experiments/IMPLEMENTATION_AUDIT.md)、[**IMPLEMENTATION_FOLLOWUP.md**](docs/experiments/IMPLEMENTATION_FOLLOWUP.md)。
> 2026-12-24 性能优化、演绎负向推断与增强 ISMCTS 专项评测见：[**V03_ENHANCED_BENCHMARK_20261224.md**](docs/experiments/V03_ENHANCED_BENCHMARK_20261224.md)。
> v0.3 攻略规则、持牌概率与单个 MAP 局面对照见：[**V03_STRATEGY_FIXED.md**](docs/experiments/V03_STRATEGY_FIXED.md)。

---

## 一、环境与规则演进

| 版本 | 牌数 / 牌种 | 核心机制 | 引擎源码 |
| --- | --- | --- | --- |
| **v0.1** | 64 张 / 9 种 | 2v2 座位与阵营（1/4 vs 2/3）、距离与马/武器、出闪、濒死自救与队友救援 | [sgs2v2/engine.py](sgs2v2/engine.py) |
| **v0.2** | 73 张 / 14 种 | 新增决斗、南蛮入侵、万箭齐发、桃园结义、五谷丰登（公开选牌与顺序响应链） | [sgs2v2/expanded.py](sgs2v2/expanded.py) |
| **v0.3** | 79 张 / 17 种 | 唯一实体牌 ID/花色/点数、乐不思蜀、兵粮寸断、闪电与自动判定阶段 | [sgs2v2/physical.py](sgs2v2/physical.py) |

所有正式智能体部署时仅接收 `Game.observe(seat)`（公开信息 + 本人手牌 + 合法可见日志），严禁访问 `full_state()` 或他人隐藏手牌。

---

## 二、快速上手

### 1. 环境依赖
核心引擎、概率推断、限深搜索、ISMCTS 与本地观战台均**仅依赖 Python 标准库**（推荐 Python 3.11+）；强化学习训练（MAPPO / VDMA）与正式绘图表需安装 [requirements.txt](requirements.txt)：

```powershell
pip install -r requirements.txt
```

### 2. 运行单元测试

```powershell
# 运行纯 Python 核心测试（引擎、推断、规则、搜索、ISMCTS）
python -m unittest discover -s tests/engine -q
python -m unittest discover -s tests/inference -q
python -m unittest discover -s tests/agents -q

# 安装 numpy/torch 后可运行全部测试
python -m unittest discover -s tests -q
```

### 3. 启动本地 Web 观战台（支持 v0.1/v0.2/v0.3 与 Enhanced ISMCTS）

```powershell
python -B -m viewer.server
```

浏览器打开 `http://127.0.0.1:8765/`，即可切换规则版本与红蓝双方算法（包含 `Enhanced ISMCTS`、`Rule-guided ISMCTS`、`structure_111`、`Heuristic`、`Minimax Search`、`FixedRule`、`Random`），单步或自动观战并实时查看动作评分、模拟统计与持牌概率估计。

### 4. 运行最新 v0.3 配对基准评测

```powershell
python -u -B -m experiments.evaluation.v03_enhanced_benchmark --workers 6
```

---

## 三、目录结构

- `sgs2v2/`：核心游戏引擎（`engine.py`、`expanded.py`、`physical.py`）、不完全信息推断模块（`inference/`：超几何校准、已知牌追踪、联合实体牌采样、精确演绎负向证据 `behavioral_beliefs.py`）与全部智能体（`agents/`：`baselines`、`probability`、`search`、`rollout`、`mcts`、`mappo`、`paper_vdma`）。
- `experiments/`：按 `calibration/`、`data/`、`tuning/`、`search/`、`evaluation/`、`training/`、`visualization/`、`maintenance/` 分类的实验与训练脚本。
- `tests/`：覆盖规则守恒、信息边界、跨局不变量、推断零矛盾、搜索剪枝等价、ISMCTS 预算核算与训练回归的单元测试。
- `viewer/`：本地单页 Web 观战与决策诊断界面。
- `docs/`：规则说明（`rules/`）、完整实验日志（`experiments/`）、实验图表（`figures/`）、参考论文（`papers/`）与开题汇报（`presentation/`）。
- `generated_data/`：顶层轻量化实验汇总 JSON 与校准模型（为控制仓库体积，`.gitignore` 默认不入库大型逐局子目录与模型权重）。

---

## 四、核心研究结论速览

### 1. 历史跨版本主线结果（详见 [ALGORITHMS_README.md](ALGORITHMS_README.md) 第七节）
- **v0.1（简化规则）**：MAPPO（100 万节点）对均衡概率规则胜率 **74.5%–75.3%**；限深对抗搜索 d5 达 **64.7%–65.5%**；论文启发 VDMA 对概率规则 **67.0%**（对 MAPPO 43.4%）。
- **v0.2（扩展锦囊）**：MAPPO 对概率规则 **55.8%–57.7%**、对固定规则 **57.4%–60.5%**；模仿预热约束版 `anchored_final` 对固定规则 **60.1%–63.3%**。
- **v0.3（实体牌与判定，修复前历史批次）**：结构化概率 `structure_111` 对 `fixed` **54.75%**；12 种子 MAPPO 对 `fixed` **55.5%**（200 万节点长训练 **59.83%**，对 `structure_111` **50.67%**）；16384 步规则续局+根先验 ISMCTS 对 `fixed` **67.50%**、对 `structure_111` **63.33%**。

### 2. 2026-12-24 回归修复与增强架构实测（详见 [V03_ENHANCED_BENCHMARK_20261224.md](docs/experiments/V03_ENHANCED_BENCHMARK_20261224.md)）
- **核心缺陷修复**：修复 v0.3 中【决斗/南蛮入侵】无法用实体【杀】响应、公开装备顺走归属追踪、观测日志嵌套拷贝隔离、弃牌组合枚举、`ordered_aoe` 顺位救桃、以及 `evaluate_state` 漏算重复手牌张数与判定区估值。
- **热路径提速**：`BeliefSearchAgent` 决策提速 **15.4×**，`RuleGuidedISMCTS` 提速 **2.5×**。
- **零矛盾演绎负向推断**：200 局 v0.3 审计中 **0 次矛盾**，无须校准即显著降低【闪】（Brier −0.01185 / LogLoss −0.03984）与【杀】（Brier −0.01537 / LogLoss −0.04151）的预测误差。
- **增强型 ISMCTS（`EnhancedInformationSetMCTSAgent`）**：在修复后 v0.3 上，同 4096 步预算且耗时更低时，正面击败原版 `prior_rule_material` 达 **72.50%（29/0/11，CI95 [62.5%, 82.5%]）**，对 `FixedRuleAgent` 达 **58.33%（h=24）/ 61.67%（h=16）**（原版仅 35.00%），对 `structure_111` 达 **55.00%**；同等 0.15s/决策墙钟时间下击败原版 `TimedRuleGuidedISMCTS` 达 **65.00%（26/0/14，CI95 [50.0%, 80.0%]）**。
