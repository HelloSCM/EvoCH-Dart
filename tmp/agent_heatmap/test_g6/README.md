# G6 认知层级收益热力图

运行 `plot_heatmap.py` 读取 [G6 benchmark](../../benchmark/G6_common_value_auction/README.md) 的 10 组 `game` 和 `action`，调用原有打分器结算 Level 0–5 的全部 36 种对阵。横轴是自身层级，纵轴是对手层级；每个格子把玩家 1 和玩家 2 两个位置在 10 组、每组 10 轮中的收益相加，即 **200 个玩家位置—轮次的累计净收益**。层级在每组对局的 10 轮中固定。

`results/G6_total_heatmap.png` 和 `.svg` 是完整的 `coolwarm` 热力图；若收益同时含正负数，色标以 0 为中点。`results/G6_levels_1_to_5_heatmap.png` 和 `.svg` 剔除 Level 0 行列，仅显示 Level 1–5 的 25 个格子，并按这 25 个值的最小值和最大值重新设定 `coolwarm` 色标，以看清层级间差异。局部图的蓝色表示**相对较低**的收益，不表示负收益；两图的颜色不能直接比较。格内数字是实际抽样回合的累计值，不是先验期望。有限样本下，Level k+1 对 Level k 的累计收益不一定最高，即使它是该对手策略下的精确期望最佳回应。

`results/G6_total_scores.csv` 保存 36 个总计格子；`G6-Qxx_scores.csv` 各保存两个玩家位置的 72 个明细格子；`all_scores.csv` 汇总明细与总计。每行还包含按玩家位置—轮次计算的平均收益，方便跨设置比较。脚本只读取 benchmark，不修改它。

运行方法：

```bash
python -m pip install -r requirements.txt
python plot_heatmap.py
```
