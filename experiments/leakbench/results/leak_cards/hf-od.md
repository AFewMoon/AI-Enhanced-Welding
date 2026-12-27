# Leak card — hf-welding-defect-od

- **title**: HF welding-defect-od (YOLO 3-class detection)
- **source**: data/raw/hf-welding-defect-od/snapshot
- **license**: CC0-1.0
- **official_splits**: train 1619 / valid 283 / test 126

## Splits

| split | items |
|---|---:|
| train | 1619 |
| valid | 283 |
| test | 126 |

## 分组泄漏（ref = train）

| 分组口径 | 总组数 | 划分 | 组数 | 命中 train 组 | 组泄漏率 | 图像泄漏率 |
|---|---:|---|---:|---:|---:|---:|
| family_fine | 965 | valid | 263 | 110 | 41.8% | 38.9% |
| family_fine | 965 | test | 120 | 56 | 46.7% | 45.2% |
| family_coarse | 299 | valid | 101 | 61 | 60.4% | 81.6% |
| family_coarse | 299 | test | 59 | 34 | 57.6% | 78.6% |

## 精确重复（sha256）

- 重复组 6 个（12 张），其中跨划分 4 组
- train: 有跨划分重复 3/1619（0.19%）
- valid: 有跨划分重复 3/283（1.06%），与 train 字节相同 0.71%
- test: 有跨划分重复 2/126（1.59%），与 train 字节相同 0.79%

## 近重复（dHash，不同阈值）

| 阈值 T | 跨划分连通分量 | 跨划分连通图像 | valid 中与 train 连通 | test 中与 train 连通 | 最大连通组 |
|---:|---:|---:|---:|---:|---:|
| 4 | 171 | 400 | 41.7% | 46.8% | 11 |
| 6 | 171 | 488 | 48.8% | 53.2% | 27 |
| 8 | 174 | 676 | 55.1% | 57.1% | 72 |
| 10 | 151 | 945 | 64.3% | 67.5% | 468 |
| 12 | 118 | 1177 | 73.9% | 75.4% | 870 |

最近邻（到 train 的最小汉明距离 ≤ T）占比（与 weldbench e1 同口径）：

- test: ≤4: 46.8%，≤6: 52.4%，≤8: 57.1%，≤10: 66.7%，≤12: 74.6%
- valid: ≤4: 41.3%，≤6: 46.3%，≤8: 53.7%，≤10: 62.9%，≤12: 71.7%

推荐分组规则 `union(family_fine, sha256, dhash<=8)`：684 组，最大组 125 张，单张组 196 个，跨官方划分的组 179 个
