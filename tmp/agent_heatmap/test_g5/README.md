# G5 认知层级收益热力图

运行 `plot_heatmaps.py` 会读取 [G5 benchmark](../../benchmark/G5_private_value_auction/README.md) 中的 `game`、`action` 文件，调用原有打分器结算 Level 0–5 的全部 36 种对阵。K=10 和 K=20 分别汇总 5 组，每组 10 轮，并将玩家 1、玩家 2 两个位置的收益相加。因此每个格子包含 **100 个玩家位置—轮次收益**。横轴是自身层级，纵轴是对手层级。

`results/` 中每个 K 都有两张热图，均提供 PNG 和 SVG：

- `G5_K10_sampled_heatmap.*`、`G5_K20_sampled_heatmap.*`：benchmark 已抽样估值与 Level 0 报价形成的实际累计收益。
- `G5_K10_expected_heatmap.*`、`G5_K20_expected_heatmap.*`：对双方独立均匀估值及策略随机报价求精确期望，再乘以相同的 100 个玩家位置—轮次数。它不依赖这 5 组的具体随机样本。

同一 K 的两张图共用从零开始的 `coolwarm` 色标，便于比较实际样本与理论期望。不同 K 的原始收益量级不同，因此分别作图、分别设定色标。拍卖收益不是零和且在当前合法报价规则下非负；对角线不要求为零。Level k+1 对 Level k 的最佳回应条件用精确期望矩阵检查；有限样本的收益排序可能不同。全部 10 组使用统一基础种子 `20261015`。

每组的 `G5-Kxx-Qxx_scores.csv` 保留两个玩家位置各 36 个格子的明细；`G5_Kxx_total_sampled_scores.csv`、`G5_Kxx_total_expected_scores.csv` 各有 36 个汇总格子。`all_sampled_scores.csv` 汇集两种 K 的组明细与汇总。期望 CSV 同时提供精确分数、十位小数近似及每个玩家位置—轮次的均值。抽样 CSV 保留累计收益与对应均值。

运行方法：

```bash
python -m pip install -r requirements.txt
python plot_heatmaps.py
```

也可用 `--k 10` 或 `--groups 1 2` 仅生成选定范围；已存在的其他 K 结果会保留在 `all_sampled_scores.csv`。脚本只读取 benchmark 文件，不修改它们。
