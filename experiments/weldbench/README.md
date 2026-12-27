# weldbench：公开焊缝数据集的实测

“材料缺陷检测中的机器学习”组会报告（`docs/papers/talks/csur-mdd-15min/`）第 11–13 页的三个数字，
全部由本目录的脚本产生。数据在 `data/raw/`（被 `.gitignore` 忽略，不随仓库分发）。

## 跑一遍（约 3 分钟，CPU 即可）

```bash
cd experiments/weldbench/src
python e1_audit.py      # -> results/e1.json：数量、家族、dHash 泄漏
python e2_knn.py        # -> results/e2.json：5-NN 全量 / 泄漏 / 干净
python e3_sandbox.py    # -> results/e3.json：合成沙盘四档对比度 x 四种做法
python figures.py       # -> ../figures/fig1…fig6.png
```

## 三个数（与幻灯片一致）

| 页 | 结论 | 数字 |
| --- | --- | --- |
| 11 | 同批零件被切到两边 | valid 81.6% / test 78.6% 的图像来自 train 出现过的家族；dHash ≤8 bit 53.7% / 57.1% |
| 12 | 泄漏把准确率抬高约 0.16–0.30 | valid 0.53 / 0.54 / 0.46；test 0.57 / 0.64 / 0.33（干净 test 仅 27 张） |
| 13 | 同一行 Otsu，读数差两个数量级 | 0.03（整图）/ 0.17（背景校正）/ 1.00（调好）/ 1.00（逐图最优）；对比度 0.30 时降到 0.59 |

## 边界

- 数据为公开焊缝缺陷数据集快照（2,028 张、5,391 框、三类），不重分发图像。
- 第 13 页是**合成数据**，只用来演示做法与难度的影响，不代表任何真实数据集上的精度。
- 干净 test 只有 27 张：方向可信，区间不可信；这条要跟着数字一起讲。
- 无 torch / scipy 依赖，纯 numpy + Pillow + matplotlib。
