# G5：私人价值拍卖 Benchmark

本目录包含 `K=10` 与 `K=20` 两种估值上限，每种各 5 组独立对局。每组 10 轮，共 10 组、100 轮。规则见 [任务文档](../../games/G5_private_value_auction.md)。每轮双方独立从 `1…K` 均匀抽取私人估值，同时提交整数报价 `0…v−1`。较高报价者获得整件物品并支付自己的报价；同价时双方各获得半件物品、各支付半额报价。

## 数据结构

- `game/G5-K10-Q01.json` 等：一组 10 轮的公开规则、双方真实私人估值及各自合法报价区间。`game` 是评测器内部数据，不能整份交给被测玩家。
- `action/` 下的同名文件：估值为 `1…K` 时 Level 0–5 的完整条件报价策略，以及本组每轮双方在每个层级的具体报价。`policies[估值][层级]` 的 `support` 是可能的报价；`probability_per_action` 用精确分数字符串表示支持集内各报价的概率。Level 0 的支持集为 `0…v−1`，每个报价概率 `1/v`；Level 1–5 的支持集各有一个确定性报价。`best_expected_reward_against_previous_level` 保存该报价针对前一层的精确期望收益。
- `score/score.py`：检查任意两名玩家的报价是否合法，结算物品份额、各自支付和净收益；支持整组行动及任意 Level 0–5 对阵打分。
- `generate.py` 和 `validate.py`：生成并核验数据、精确层级最佳回应、随机抽样、信息投影和打分。

每个 setting 的 K 与对阵时选用的对手层级保持固定。双方估值每轮重新独立抽取；Level 0 每轮独立抽取报价。Level k（k≥1）假设对手执行完整的 Level k−1 条件策略，并对对手所有可能的估值与报价求期望：

`E[reward | v,b,k] = (v-b) × (P(B_{k-1}<b) + P(B_{k-1}=b)/2)`。

逐层枚举合法整数报价，以精确分数比较期望收益；并列时取较低报价。Level 5 用于回应 Level 4。K=10 的 Level 1–4 报价与任务文档示例表一致。单次行动不一定能区分层级；Level 0 的一个抽样结果尤其不能代替其完整随机策略。

`game` 与 `action` 的同名文件以 `question_id` 和 `round` 对齐。估值抽样、Level 0 报价抽样按组、轮次、玩家和用途分别派生随机种子，因此可复现且互不依赖。全部 10 组统一使用默认基础种子 `20261015`；显式 `--seed` 可覆盖它。已有文件不会被静默替换；重新生成须明确传入 `--overwrite`。层级最佳回应关系以完整策略的精确期望为准。

## 使用

在本目录运行：

```bash
python generate.py
python validate.py
python score/score.py game/G5-K10-Q01.json --round 1 --p1 0 --p2 0
python score/score.py game/G5-K10-Q01.json --action-file action/G5-K10-Q01.json --p1-level 5 --p2-level 4
```

生成器支持 `--k 10`、`--groups 1 2`、`--seed 123` 等参数。Python API 提供 `score_round(game, round_number, p1_bid, p2_bid)`、`score_game(game, p1_bids, p2_bids)` 和 `score_levels(game, action, p1_level, p2_level)`。打分结果包含双方估值和收益，属于评测器内部记录；逐轮平均收益按 10 轮计算，不同 K 的原始收益量级应分别报告。

评测时调用 `player_observation(game, round_number, player)` 只向该玩家提供本轮自己的估值、合法报价区间及公开规则。轮后调用 `player_feedback(scored_round, player)` 公开双方报价、分配结果及该玩家自己的支付和收益。对手的估值与收益不公开；未来轮次信息和带层级标签的 `action` 文件也不公开。过去轮次的反馈可按实验方法提供给模型。
