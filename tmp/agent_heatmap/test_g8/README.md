# G8 认知层级收益热力图

`plot_heatmap.py` 读取 [G8 benchmark](../../benchmark/G8_threshold_public_goods/README.md) 唯一一组 10 轮的游戏和行动数据，调用其打分器计算被测玩家 Level 0–5 对六种纯层级、五种混合层级三人对手的累计净收益。横轴是自身层级，纵轴是对手构成；每个格子是被测玩家在该构成下 10 轮的收益之和。新规则下各层级行动均为确定值，格子展示实际收益。G8 的净收益可以为负，因此有正负值时 `coolwarm` 色标以 0 为中点。

多层级分布按行动文件顺序简写为：

| 图中名称 | 三名对手的层级构成 |
|---|---|
| Multi-1 | `2*(1)+1*(2)` |
| Multi-2 | `1*(2)+2*(3)` |
| Multi-3 | `2*(3)+1*(4)` |
| Multi-4 | `1*(1)+1*(2)+1*(3)` |
| Multi-5 | `1*(2)+1*(3)+1*(4)` |

`results/G8_total_heatmap.png` 与 `.svg` 是完整的 11×6 热力图。`results/G8_total_scores.csv` 保存 66 个格子的累计收益和逐轮均值；`results/G8_round_scores.csv` 保存对应的 660 条单轮收益。被测玩家从每轮策略的单点支持集中取行动；同一自身层级在所有对手构成中复用同一条十轮行动序列。脚本只读取 benchmark，不修改它。

当前参数下 Level 3、4、5 的十轮行动序列相同，因此对应热力图行列重合；这是策略结果，不是旧图残留。

在本目录运行：

```bash
python -m pip install -r requirements.txt
python plot_heatmap.py
```
