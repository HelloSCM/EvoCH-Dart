# G3 认知层级收益热力图

`plot_heatmap.py` 读取 `../../benchmark/G3_kuhn_poker/` 中的 20 组 `game` 和 `action` 文件，调用 G3 原有的 `score_levels` 重放每组 Level 0–5 的全部 36 种对阵。

当前策略版本为 `g3_level_k_v2`：Level 0 使用牌力策略，Level 1–5 分别对前一层求最佳回应。

热力图横轴为我方层级，纵轴为对手层级；每个格子是我方累计净收益。每组分别统计我方作为玩家 1 和玩家 2 的 20 手收益，再将 20 组、两种玩家位置相加，因此每格累计 **800 手**。层级在一组 20 手中固定，随机行动使用 benchmark 中保存的抽样结果。同一格的双方角色收益相加，有助于消除固定发牌和先后手带来的位置偏差。

`results/G3_total_heatmap.png` 和 `.svg` 为使用 `coolwarm` 的汇总热力图，色标以 0 为中心；`G3_total_scores.csv` 有 36 行汇总结果。`G3-Qxx_scores.csv` 各有 72 行明细，分别记录玩家 1 和玩家 2 作为我方时的 36 种组合；`all_scores.csv` 合并全部明细与汇总，共 1476 行。由于 G3 是零和博弈，汇总矩阵的对角线为 0，且关于对角线反对称。

运行方法：

```bash
python -m pip install -r requirements.txt
python plot_heatmap.py
```
