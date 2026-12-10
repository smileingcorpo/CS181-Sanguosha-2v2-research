# 游戏引擎代码索引

本文对应[真人玩家规则书](CURRENT_GAME_RULES.md)，用于定位实现这些规则的代码。

## 1. 核心代码在哪里

**游戏规则的核心实现集中在 [`sgs2v2/engine.py`](../../sgs2v2/engine.py) 的 `Game` 类中。** 牌堆、玩家状态、距离、合法动作、卡牌结算、回合推进和胜负判定都在这个文件内；目前没有独立的卡牌类、玩家类或距离模块。

这个文件只依赖 Python 标准库，可单独运行，不需要导入概率推断、搜索或其他智能体。

配套文件如下：

| 文件 | 用途 |
|---|---|
| [`sgs2v2/engine.py`](../../sgs2v2/engine.py) | 规则与对局状态的核心实现 |
| [`tests/test_sgs2v2_engine.py`](../../tests/test_sgs2v2_engine.py) | 引擎的自动化测试 |
| [`sgs2v2/__init__.py`](../../sgs2v2/__init__.py) | Python 包入口，当前为空，不包含规则逻辑 |
| [`CURRENT_GAME_RULES.md`](CURRENT_GAME_RULES.md) | 面向玩家的中文规则书 |

## 2. 规则与函数的对应关系

以下名称均位于 `sgs2v2/engine.py`。行号对应本次整理时的代码，后续修改可按函数名搜索。

| 规则功能 | 位置 | 主要职责 |
|---|---|---|
| 卡牌种类与数量 | `CARD_COUNTS`，第 15 行 | 定义九类卡牌，共 64 张 |
| 决策阶段 | 阶段常量，第 26 行 | 出牌、弃牌、响应闪、自救、队友救援 |
| 非法动作 | `IllegalAction`，第 31 行 | 表示当前选择不合法 |
| 开局 | `Game.__init__()`、`reset()`，第 36、41 行 | 设置随机种子、洗牌、发牌并开始首回合 |
| 玩家与阵营 | `_new_player()`，第 71 行 | 初始化体力、手牌、装备、存活状态和阵营 |
| 行动记录 | `_event()`，第 81 行 | 记录公开事件或只允许指定玩家看到的事件 |
| 胜利判定 | `_team_alive()`、`_check_winner()`，第 89、92 行 | 检查阵营是否还有存活玩家，确定获胜方 |
| 回合开始 | `_begin_turn()`，第 100 行 | 摸牌、重置本回合用牌次数并进入出牌阶段 |
| 回合结束 | `_next_alive()`、`_end_turn()`，第 111、118 行 | 跳过阵亡者，推进回合；检查 200 回合上限 |
| 摸牌与洗牌 | `_draw_cards()`，第 134 行 | 逐张摸牌，牌堆用尽时回收并打乱弃牌堆 |
| 距离与攻击范围 | `distance()`、`attack_range()`，第 147、162 行 | 处理存活座次、两类马和武器 |
| 合法选择 | `legal_actions()`，第 178 行 | 根据阶段、手牌、距离、目标与次数限制，列出允许的选择；弃牌组合也在这里生成 |
| 当前决策者 | `current_player()`，第 246 行 | 返回此刻需要做选择的玩家，终局返回 `None` |
| 玩家可见信息 | `observe()`，第 249 行 | 提供公开局面、本人的手牌及本人可见的历史记录 |
| 完整状态快照 | `full_state()`，第 278 行 | 包含所有手牌与牌堆顺序，供测试和调试使用 |
| 用牌与结算区 | `_consume_hand_card()`、`_finish_resolving()`，第 288、296 行 | 消耗手牌，记录出牌；效果完成后将结算中的牌移入弃牌堆 |
| 濒死与杀的收尾 | `_start_dying()`、`_finish_kill()`，第 300、306 行 | 进入救援流程，完成后返回攻击者或结束对局 |
| 自动推进 | `_advance_automatic()`，第 315 行 | 处理无需选择的事件，停在下一个需要玩家决定的位置 |
| 队友与伤害 | `_ally()`、`_resolve_unblocked_kill()`，第 364、368 行 | 查找存活队友，结算未被闪抵消的杀及后续濒死 |
| 阵亡 | `_kill_player()`，第 378 行 | 标记阵亡，将手牌和装备公开移入弃牌堆 |
| 执行一次选择 | `step()`，第 388 行 | 验证选择，执行出牌、响应、救援或弃牌，并推进结算 |
| 复制局面 | `clone()`，第 499 行 | 深拷贝当前游戏，供分支模拟和测试使用 |
| 牌数守恒 | `card_conservation()`，第 503 行 | 汇总牌堆、弃牌堆、手牌、装备与结算区中的卡牌 |
| 随机对局自检 | `run_random_game()`，第 510 行 | 从合法动作中随机选取，运行至终局；用于检查对局能否正常结束 |

注意：`step()` 不代表“一整个角色回合”。出一张牌、响应一次闪、救援一次或选择一次弃牌，都可能是一次调用。一次调用之后，当前需要决定的玩家可能发生变化。

## 3. 各类卡牌具体在哪里结算

卡牌的“能否使用”主要看 `legal_actions()`，“使用后发生什么”主要看 `step()`，无闪、濒死等强制处理还会进入辅助函数。

| 卡牌或选择 | `step()` 中的动作类型 | 后续处理 |
|---|---|---|
| 杀 | `use_kill` | 进入响应闪；未抵消则由 `_resolve_unblocked_kill()` 扣血 |
| 闪 | `play_dodge`；放弃响应为 `pass` | 抵消杀，或继续伤害结算 |
| 桃（主动回复） | `use_peach` | 本人回复 1 点体力 |
| 桃（濒死救援） | `play_rescue_peach`；放弃为 `pass` | 自救或队友救援；救援成功后完成杀的结算 |
| 无中生有 | `use_draw2` | 调用 `_draw_cards()` 摸两张 |
| 过河拆桥 | `use_dismantle` | 随机弃目标一张手牌，或弃掉指定装备 |
| 顺手牵羊 | `use_steal` | 随机取得目标一张手牌，或取得指定装备 |
| 武器、进攻马、防御马 | `equip` | 放入对应装备栏，并弃置旧装备 |
| 结束出牌 | `end_play` | 进入弃牌阶段，并继续自动推进 |
| 弃牌 | `discard` | 按选择的牌组合弃置，再结束回合 |

**编号换算：** 玩家规则中的 1、2、3、4 号，在代码中为 `0、1、2、3`。`team=0` 对应真人 1、4 号，`team=1` 对应真人 2、3 号。`current` 表示当前决策者；在响应和救援期间，它可能不是当前角色回合的拥有者。

## 4. 最小调用方式

从项目根目录运行 Python，或在自己的脚本中使用：

```python
from sgs2v2.engine import Game

game = Game(seed=1)
seat = game.current_player()
observation = game.observe(seat)
actions = observation["legal_actions"]

# 示例：执行合法动作列表中的第一个动作。
# 实际对局时，这个选择可以来自真人界面或智能体。
game.step(actions[0])

# 每次行动后重新读取当前决策者和合法动作。
next_seat = game.current_player()
if next_seat is not None:
    next_observation = game.observe(next_seat)

# game.terminal 表示是否结束；winner 为 0 或 1 表示获胜阵营。
# 只有 terminal 为 True 时，winner 为 None 才表示平局。
```

实际决策应使用 `observe()`。`full_state()` 包含其他玩家手牌和未来牌堆顺序，不是玩家可用的信息。`step()` 返回的观测属于行动推进后的当前决策者，调用方应重新确认其身份。

## 5. 测试与运行入口

引擎测试统一位于 `tests/test_sgs2v2_engine.py`，目前包含 8 项测试，覆盖开局与隐藏信息、距离与阵亡座次、随机对局结束和牌数守恒、杀的响应与伤害、救援顺序、顺手牵羊的私有记录、种子复现与复制、弃牌组合去重。这些是现有覆盖范围，不代表每条规则均有独立测试。

```powershell
# 运行引擎测试
python -B -m unittest tests.test_sgs2v2_engine -v

# 可选：直接运行一局随机合法对局自检，输出终局统计
python -B -m sgs2v2.engine --games 1 --seed 1
```

## 6. 与其他代码的关系

- `viewer/server.py` 与 `viewer/index.html`：调用引擎并显示对局，不是核心规则的实现位置。
- `sgs2v2/heuristic_agent.py`、`probability_inference.py`、`belief_sampling.py`、`belief_rollout_agent.py`、`belief_search_agent.py` 等：推断局面或选择动作，属于智能体部分。
- `experiments/`：调用引擎进行数据生成、对局比较和结果分析。
- `generated_data/` 中的 `source_snapshot/`：实验保存的代码副本。修改当前规则应编辑工作区的 `sgs2v2/engine.py`；快照用于复现实验。

本次只整理代码索引，没有移动源码或修改规则。