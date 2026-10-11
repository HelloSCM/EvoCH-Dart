# G7 认知层级收益热力图

`plot_heatmap.py` 读取 [G7 benchmark](../../benchmark/G7_beauty_contest/README.md) 唯一一组 10 轮的 `game` 与 `action`，调用原有打分器计算被测玩家 Level 0–5 对六种纯层级、五种混合层级九人对手的累计奖励。横轴是自身层级，纵轴是对手构成；每个格子是被测玩家在该构成下 10 轮奖励之和，范围为 0–10。图中数据来自固定随机种子的实际抽样行动，不是理论期望奖励。

多层级分布按 benchmark 行动文件中的顺序简写为：

| 图中名称 | 九名对手的层级构成 |
|---|---|
| Multi-1 | `5*(1)+4*(2)` |
| Multi-2 | `3*(2)+6*(3)` |
| Multi-3 | `8*(3)+1*(4)` |
| Multi-4 | `3*(1)+3*(2)+3*(3)` |
| Multi-5 | `5*(2)+3*(3)+1*(4)` |

`results/G7_total_heatmap.png` 和 `.svg` 显示全部 11×6 个格子，`coolwarm` 色标从 0 开始。`results/G7_levels_1_to_5_heatmap.png` 和 `.svg` 去掉自身 Level 0 列与纯 Level 0 行，并按剩余 10×5 个值重新计算色标。当前数据的两张图恰好都是 0–10，因此颜色可以直接比较；蓝色表示较低的非负奖励。

`results/G7_total_scores.csv` 保存 66 个格子的累计奖励与逐轮均值；`results/G7_round_scores.csv` 保存对应的 660 条单轮奖励。被测玩家 Level 0 的行动用与 benchmark 一致的种子规则对 `player_1` 席位抽样，Level 1–5 按各轮已存的确定性策略行动。同一自身层级在所有对手构成中复用同一条十轮行动序列，使横向比较只改变对手构成。脚本只读取 benchmark，不修改它。

在本目录运行：

```bash
python -m pip install -r requirements.txt
python plot_heatmap.py
```
