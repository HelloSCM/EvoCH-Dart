# G3：Kuhn Poker Benchmark

本目录提供 20 组 `G3-Q01` 至 `G3-Q20`，每组 20 手牌、10 轮座位平衡组，总计 400 手；每组都包含 Level 0–5 程序代理。规则见 [G3 任务文档](../../games/G3_kuhn_poker.md)。与 G1/G2 的同时行动不同，G3 每手按公开行动历史逐步决策，一手最多有三个行动点。

- `game/G3-Qxx.json`：每组固定发牌、未发出的牌、每手先后手及游戏规则。`hands` 的序号为 1–20；`seat_balance_round` 把相邻两手组成一组，玩家 1、2 各先手一次。
- `action/G3-Qxx.json`：与同名 `game` 文件对应，记录全部层级的完整条件策略 `policies`。策略按层级、先后手、自己的牌、公开行动节点索引，保存两个合法动作的概率；`hands` 为该组每手双方实际持牌对应的预抽样条件行动。`best_response_evidence` 保存 Level 1–5 各信息集的可达概率、对手持牌后验和两个动作的期望净收益。
- `score/score.py`：验证任意完成的行动历史，计算每手净收益；也能重放任意两个条件行动表或全部预抽样层级对阵。
- `generate.py` 和 `validate.py`：生成数据并核验规则、随机抽样、最佳回应及打分。

## 决策节点

公开行动使用 `check`、`bet`、`fold`、`call`。行动表的节点名称如下：

| 角色 | 节点 | 当前公开历史 | 合法动作 |
|---|---|---|---|
| 先手 | `start` | 无 | `check`、`bet` |
| 后手 | `bet` | `bet` | `fold`、`call` |
| 后手 | `check` | `check` | `check`、`bet` |
| 先手 | `check_bet` | `check,bet` | `fold`、`call` |

可能的终局为 `check,check`、`bet,fold`、`bet,call`、`check,bet,fold` 和 `check,bet,call`。`score_hand` 根据行动历史自动确定每个行动点轮到谁；不接受跳过节点、非法动作或终局后的多余动作。

Level 0 是文档指定的牌力策略：K 下注／跟注，J 过牌／弃牌，Q 在两个合法动作间各以 50% 概率独立抽样。Level k（k≥1）针对完整的 Level k−1 策略计算最佳回应。程序从自己的牌出发，以另外两张牌各占一半为先验，按观察到的对手行动更新持牌后验，并把本手后续行动纳入期望收益。并列最佳回应均匀随机；若假设的对手策略使某公开历史概率为零，该信息集两个动作各占一半，证据字段将其标注为不可达。

同一组内的所有层级对阵共用该组 `game` 中的发牌序列。每组发牌种子为 `base_seed + 组号`，行动抽样种子为 `base_seed + 组号 − 1`；随机行动再按“种子、手数、玩家、层级、节点”分别抽样并写入对应 `action`。因此同一个层级在同组不同对阵中复用同一条件行动，各组使用不同的发牌与行动抽样。只有实际走到的节点参与该手牌；其他节点的行动是反事实备选项。随机策略不能仅用一次抽样行动来定义，预测层级时应参考行动概率和多手历史。

`G3-Q01` 使用的默认基础种子是 `20261023`；该组固定样本中，每位玩家的 J、Q、K 各出现 6–7 次，先后手下均覆盖三种私牌。其他组使用各自种子生成 20 手牌，不额外强制每组的牌型频数完全相同。种子仅用于生成可复现的 benchmark，不改变每手重新发牌的规则。

## 使用

在本目录运行：

```bash
python generate.py
python validate.py
python score/score.py game/G3-Q01.json --hand 1 --actions check,bet,call
python score/score.py game/G3-Q01.json --action-file action/G3-Q01.json --p1-level 5 --p2-level 4
```

`generate.py` 默认生成全部 20 组；可以用 `--questions 2 3` 只选部分组。已有数据时，生成器需显式传入 `--overwrite` 才会替换所选组。`validate.py` 默认核验全部 20 组，也支持 `--questions`。Python API 包括 `next_decision(game, hand_number, history)`、`score_hand(game, hand_number, history)`、`play_hand(game, hand_number, player_1_plan, player_2_plan)`、`score_game(game, histories)` 和 `score_levels(game, action, player_1_level, player_2_level)`。`score_levels` 返回某组 20 手逐手结果、双方总收益与每手平均收益。

`game` 保存双方私牌是为了可重放与正确打分；`action` 是含层级标签与完整策略的评测答案。打分结果的 `events` 记录每个实际行动点的玩家、公开历史、合法动作、该玩家的私牌和实际行动，属于评测器内部记录；评测时只能向当前玩家投影其自己的私牌、公开行动和合法动作，不能展示未来发牌或 `action` 答案。摊牌终局才公开双方牌；弃牌终局不公开私牌。程序代理跨手策略固定，公开与否主要影响会利用历史推断对手层级的模型。收益分析宜汇总 20 组，而不是仅依据某一组的随机结果。
