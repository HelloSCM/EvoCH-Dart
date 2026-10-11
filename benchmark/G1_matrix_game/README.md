# G1：双人矩阵博弈 Benchmark

本目录包含 10 道题（`G1-Q01` 至 `G1-Q10`），每题一个固定动作数量的 setting，共 10 轮。规则见 [任务文档](../../games/G1_matrix_game.md)。

目录内容：

- `game/G1-Qxx.json`：原始游戏。`payoff_matrix[行][列]` 是 `[玩家 1 收益, 玩家 2 收益]`；行对应 `player_1_actions`，列对应 `player_2_actions`。每轮双方同时行动，并在行动前看到当轮完整矩阵。
- `action/G1-Qxx.json`：同题 10 轮中双方 Level 0–5 的程序化行动。`level_0_average_payoffs.numerators` 记录各动作收益之和，除以 `denominator` 即为平均收益；`level_1_assumed_opponent_action` 记录 Level 1 的假设。
- `score/score.py`：按矩阵为任意合法行动打分，不要求行动来自程序代理。

Level 0 选择自身平均收益最高的动作；Level k（k≥1）对另一位玩家的 Level k−1 行动作唯一最佳回应。若任一层出现并列最优，则整张矩阵重新生成。每道题中，任意两个层级在 10 轮中的行动序列，对每位玩家都不完全相同，只有 G1-Q01 的 Level 1 与 Level 5 例外：2×2 矩阵在这些规则下必然使这两个层级同动作。该例外在 `action/G1-Q01.json` 的 `unavoidable_level_equivalences` 字段中标注。Level 5 用于回应 Level 4；当前不生成 Level 6。

收益数值为 `[-5, 10]` 内的整数。生成器从所有可能的收益二元组中无放回抽样，并筛掉不满足条件的矩阵。每张矩阵中 `[玩家 1 收益, 玩家 2 收益]` 二元组互不重复，且是一般和；两个位置可共享单个收益数字。`game` 文件中的 `checks` 记录矩阵生成时的这两项校验结果。

生成时使用独立的题目随机数种子 `base_seed + 题号`。初次生成：

```bash
python generate.py --seed 20261009
```

已有文件时必须显式指定 `--overwrite` 才会替换。打分示例：

```bash
python score/score.py game/G1-Q01.json --round 1 --p1 A1 --p2 B1
```

生成后可运行 `python validate.py`，核查全部 100 张矩阵、每层行动、10 轮层级轨迹，以及每个合法行动组合的打分结果。

Python 调用可使用 `score_round(game, round_number, p1_action, p2_action)`，或以双方各 10 个行动序列调用 `score_game(game, p1_actions, p2_actions)`，后者返回逐轮收益、总收益和平均收益。评测时只应向模型展示当前可见的游戏信息及过去轮次已公开的行动和收益；`action` 文件中的层级标签用于评测与分析。
