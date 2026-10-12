# Task 1 汇总

运行 `python tasks/1_predict/summary/generate.py`，可从当前 `question/`、`answer/`、`output/` 和 `result/` 重新生成四个 Qwen3 模型的汇总。生成器核对每道题的题面哈希、案例和轮次信息，并校验各游戏逐轮及总体正确数与选用的评分文件一致。1.7B 不纳入 summary。

模型目录使用 `qwen3_4b`、`qwen3_8b`、`qwen3_14b`、`qwen3_30b_a3b`。准确率均以百分数保存，不带 `%` 符号。G1–G3、G8 用等价层级准确率；G4–G7 用严格原始层级准确率。没有有效最终数字的预测在 JSON 中记为 `null`，评分时计为错误。

## accuracy/：根目录两张跨模型汇总 CSV

- `all_models_accuracy_by_round.csv`：第 1–10 轮及十轮总体各占一行，列为四个模型；数值取对应模型逐轮表中的 `all_games`，即八游戏等权平均。不含 G1–G8 列。
- `all_models_max_accuracy_by_level.csv`：Level 0–5 及六层级总体各占一行，列为四个模型；数值取对应模型层级表中的 `all_games`。不含 G1–G8 列。

## accuracy/<model>/：每模型两张 CSV

- `accuracy_by_round.csv`：第 1–10 轮各占一行，列为 G1–G8 和 `all_games`；最后一行 `overall_10_rounds` 是各游戏十轮总准确率。`all_games` 对八个游戏组等权平均。
- `max_accuracy_by_level.csv`：原始认知层级 Level 0–5 各占一行。每个游戏格子取该层级在**十个观察轮次中的最高准确率**，各轮分母均为该游戏该层级的案例数；`all_games` 对八个游戏组等权平均。最后一行 `overall_6_levels` 对六个层级的最高准确率等权平均。该表用于查看各层级达到过的最高水平，不能与十轮总准确率混用。

## prediction/：逐案例预测 JSON

目录结构与 `answer/` 对应：`prediction/<model>/g1/…g8/<case_id>.json`，每模型共 378 个文件。每个文件包含 `case_id`、`task_id`、`source_question_id`、`model`、`turn_count`、`source_result` 和十项 `predictions`；每项记录 `turn`、`source_round`、`predicted_level`。JSON 不复制标准答案中的 `gold_level`。

当前结果来源遵循已确定的实验口径：14B 的 G1–G7 使用正式结果，G8 使用首轮；4B、8B、30B-A3B 在 G1、G7、G8 的补跑轮次使用高预算直接替换；8B、30B-A3B 在 G3–G6 已补跑的游戏采用“两次有一次正确”结果；其余使用首轮。每个预测 JSON 的 `source_result` 指向实际采用的评分文件。“两次有一次正确”利用标准答案挑选输出，属于 oracle 统计口径。
