# G2：差值奖励选数博弈 Benchmark

本目录只有一组游戏 `G2-Q01`，包含规则文档指定的 10 轮。每轮双方同时从公开区间 `[L,U]` 中选择整数；若某人恰好比对手少 `d`，则在所选数字的基础收益上增加当轮奖励 `U−L+10`。规则与参数见 [G2 任务文档](../../games/G2_gap_bonus_number_choice.md)。

- `game/G2-Q01.json`：十轮原始参数 `[L,U]`、`d` 和公开的奖励数值。
- `action/G2-Q01.json`：双方每轮 Level 0–5 的行动，以及策略版本和循环周期。双方策略对称，行动分别保存以便按玩家查询。
- `score/score.py`：为任意合法行动返回基础收益、奖励获得情况、奖励额和最终收益；可累计十轮总收益与平均收益。

Level 0 固定选 `U`；Level k 对对手的 Level k−1 行动 `x`，在 `x−d≥L` 时选 `x−d`，否则选 `U`。层级在十轮对局内固定，每轮按当轮参数重新计算行动。Level 5 用于回应 Level 4，当前不生成 Level 6。十轮完整行动序列可区分全部六个层级。

奖励取 `U−L+10`，因此合法的差值回应比没有奖励时最优的 `U` 至少多得 10 分。奖励依轮次为 `25、22、17、26、19、13、16、18、18、15`。

在本目录运行：

```bash
python generate.py
python validate.py
python score/score.py game/G2-Q01.json --round 7 --p1 23 --p2 25
```

输出文件已有时，`generate.py` 需要 `--overwrite` 才会替换。十轮打分可在 Python 中调用 `score_game(game, player_1_actions, player_2_actions)`，或通过 `--p1-sequence` 和 `--p2-sequence` 传入各 10 个逗号分隔整数。`action` 只记录程序代理行动；实际收益由两位玩家的行动组合决定，评测时调用 `score` 计算。
