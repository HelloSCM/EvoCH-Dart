# G6：共同价值拍卖 Benchmark

本目录有 10 组独立对局，每组 10 轮，共 100 轮。两名玩家逐轮同时密封报价，真实价值 `V` 独立均匀抽自整数 `20…90`，双方各自的误差 `ε` 独立均匀抽自 `−10…10`；每人出价前只看到自己的私人信号 `s=V+ε`（范围 `10…100`）。合法报价为整数 `0…100`，不要求低于信号。高价者以自身报价买下整件物品；同价时双方各得半件并各付半价。收益可能为负。完整规则见[任务文档](../../games/G6_common_value_auction.md)。

## 文件与信息边界

- `game/G6-Q01.json` 至 `G6-Q10.json`：每组 10 轮的真实价值、双方误差和私人信号。这是评测器内部数据，不能直接交给玩家。
- `action/` 下的同名文件：`policies[信号][层级]` 保存 Level 0–5 对每个可能信号的完整条件报价策略；`rounds` 保存每轮双方在所有层级的具体报价。该文件含层级标签，也不能交给玩家。
- `score/score.py`：计算任意两个合法报价的物品份额、支付和净收益，支持整组行动或指定两名程序化代理层级对阵。
- `generate.py` 与 `validate.py`：复现数据，并独立核验后验、逐层最佳回应、信息投影和打分。

轮前调用 `player_observation(game, round_number, player)`：只提供公开规则与该玩家自己的当轮信号，不包含真实价值、对手信号或未来轮次。轮后调用 `player_feedback(scored_round, player)`：返回真实价值、对手报价和该玩家自己的收益，不直接返回任何一方的信号或误差。玩家已知自己的报价，可以结合轮后公开信息重建结算；由于共同价值和双方报价均已知，双方收益事实上都可推算。报价也可能间接透露私人信号的信息，但信号不会作为字段公开。完整 `game`、`action` 及 `score_round` 的内部结果都不应当原样作为玩家输入。

## 认知层级

Level 0 直接报自己的信号 `b₀(s)=s`。Level k（k=1…5）假设对手按 Level k−1 的完整条件策略报价，逐一枚举自己的合法报价、与自己信号相容的真实价值以及给定真实价值下的对手信号，选择期望收益最高的报价；若并列，取较低报价。给定自己的信号 `s`，相容的真实价值是 `max(20,s−10)…min(90,s+10)`，这些值在条件后验下等概率；给定 `V`，对手信号在 `V−10…V+10` 上均匀分布。由此计算的期望收益使用精确分数保存于 `best_expected_reward_against_previous_level`。

不同层级可能对同一信号报相同价格，这是策略计算的自然结果，不做人工区分。例如信号为 75 时 Level 0–5 的报价依次为 `75, 64, 64, 64, 64, 68`。程序化代理每轮按固定层级和当轮信号报价，不使用历史反馈更新自身策略。

所有 10 组默认基础种子为 `20261015`，组种子为基础种子加 `6000+组号`。每轮的共同价值和两位玩家的误差用独立派生的随机种子采样，可复现且互不影响。已有数据不会被静默覆盖；如需重建须明确使用 `--overwrite`。改变范围或规则后，必须重新计算整张策略表，旧行动文件不再适用。

## 使用

在本目录运行：

```bash
python generate.py
python validate.py
python score/score.py game/G6-Q01.json --round 1 --p1 55 --p2 60
python score/score.py game/G6-Q01.json --action-file action/G6-Q01.json --p1-level 5 --p2-level 4
```

`generate.py` 支持 `--groups 1 2`、`--seed 123`、`--overwrite`。Python API 提供 `score_round(game, round_number, p1_bid, p2_bid)`、`score_game(game, p1_bids, p2_bids)`、`score_levels(game, action, p1_level, p2_level)`、`player_observation(...)` 与 `player_feedback(...)`。过去轮次的玩家反馈是否提供给模型，由具体实验设置决定。
