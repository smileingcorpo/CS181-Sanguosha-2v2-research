# 游戏引擎代码索引

更新时间：2026年12月19日。最终冻结版玩家规则见 [v0.3](三国杀2v2最终牌组规则_v0.3.md)，固定实体牌表见 `v0.3_card_manifest.json`。旧版玩家规则分别见 [v0.1](CURRENT_GAME_RULES.md) 与 [v0.2扩展版](EXPANDED_GAME_RULES_v0.2.md)。

## 核心文件

| 文件 | 作用 |
| --- | --- |
| `sgs2v2/engine.py` | 基础回合、手牌与装备、距离、原9类牌、濒死救援、胜负、规则版本入口 |
| `sgs2v2/expanded.py` | v0.2新增5类牌；决斗交替响应、群体目标队列、公开选牌、结算中救援后的恢复 |
| `sgs2v2/physical.py` | v0.3实体牌、花色点数、判定区与三种延迟锦囊、实体牌隐藏世界重建与唯一性守恒 |
| `tests/engine/test_physical_cards.py` | 最终牌组清单冻结、判定与跳阶段、闪电传递与救援、实体牌身份与基础智能体兼容性 |
| `tests/engine/test_sgs2v2_engine.py` | 原规则的回归测试 |
| `tests/engine/test_expanded_cards.py` | 新牌、连续结算、次数限制、牌量守恒与模拟状态重建 |

`Game(seed=1)`仍然创建64张的v0.1；`Game(seed=1, ruleset="v0.2")`创建73张的扩展规则。v0.2由`ExpandedGame`扩展基础引擎，避免修改旧牌的行为。

`Game(seed=1, ruleset="v0.3")`创建最终79张、17种牌的`PhysicalGame`，在v0.2之上补充花色、点数和判定；默认规则仍是v0.1，不会静默改变旧实验。v0.3为自定义研究牌组，不是官方全牌池。

## 常用入口

- `Game.reset()`：重新开局，保留所选规则版本。
- `Game.legal_actions()`：当前真正需要作选择的玩家可以采用的动作；响应、救援和公开选牌也属于决策。
- `Game.observe(seat)`：该座位自己的手牌及公开信息，供智能体使用。
- `Game.step(action)`：执行一项合法动作，推进自动结算，直到下一项决策或终局。
- `Game.clone()`：独立复制模拟状态。
- `Game.card_conservation()`：统计牌堆、弃牌、手牌、装备、正在结算的牌；v0.2还统计公共牌池。
- `Game.full_state()`：完整调试状态，含隐藏信息，不得作为实战智能体观测。

v0.2的`effect`保存原回合玩家、牌的使用者、响应双方或尚待处理的目标队列；`pending`表示当前响应或濒死处理。救援后要恢复`effect`，不能直接跳回普通出牌。

## 最小运行示例

```python
from sgs2v2.engine import Game

game = Game(seed=1, ruleset="v0.2")
while not game.terminal:
    observation = game.observe(game.current)
    # 示例用随机动作；可替换为agent.choose_action(observation)。
    action = game.policy_rng.choice(observation["legal_actions"])
    game.step(action)
```

座位内部编号0至3，分别对应玩家规则的1至4号。阵营0为内部0、3号，阵营1为内部1、2号。

## 相关配套

- `sgs2v2/agents/probability/agent.py`：可见牌量与规则评分，支持随规则变化的牌库。
- `sgs2v2/agents/search/agent.py`：从合法观测和采样手牌重建模拟器，保留结算队列和公共牌池。
- `sgs2v2/inference/private_card_knowledge.py`：包括五谷公开取牌在内的已知手牌记录。
- `sgs2v2/agents/mappo/features.py`与`features_v2.py`：分别对应旧、新规则；旧模型不自动获得新牌能力。
- `viewer/server.py`、`viewer/index.html`：网页运行与观战，不代替引擎裁定规则。
- `experiments/evaluation/benchmark_expanded.py`：新规则配对功能比赛与搜索兼容性检查。

旧实验`source_snapshot/`只供复现实验，修改当前游戏应编辑上表的主代码，不修改历史快照。