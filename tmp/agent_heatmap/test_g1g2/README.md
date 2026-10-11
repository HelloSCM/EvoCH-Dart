# G1/G2 认知层级收益热力图

运行 `plot_heatmaps.py` 会读取 `../../benchmark/` 中 G1、G2 的 `game` 和 `action` 文件，并调用各任务原有的 `score_game` 计算 Level 0–5 对阵的累计收益。

横轴是我方层级，纵轴是对方层级；每个 cell 的数字是我方原始收益总和。G1 逐题计算后，将 10 个 setting 中我方分别处于玩家 1、玩家 2 位置的收益相加，因此每格累计 **200 轮**，只画一张热力图。G2 双方对称，每格累计 **10 轮**，也只画一张图。两张图均使用 `coolwarm`，各自使用适合自身收益尺度的色标。

结果保存在 `results/`：`G1_total_heatmap` 和 `G2-Q01_heatmap` 各有 PNG、SVG 版本；对应的 `G1_total_scores.csv`、`G2-Q01_scores.csv` 各有 36 行，`all_scores.csv` 汇总这 72 个 cell。另保留 G1 各 setting 的 `G1-Qxx_scores.csv` 作为核查明细，每份 72 行（两个玩家位置各 36 个组合）。层级在每道题的十轮中固定，行动按每轮对应层级读取。

运行方法：

```bash
python -m pip install -r requirements.txt
python plot_heatmaps.py
```
