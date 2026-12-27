# Leak card — riawelc

- **title**: RIAWELC — Radiographic Images for Automatic Weld Defects Classification (4-class)
- **source**: data/raw/riawelc/extracted (GitHub stefyste/RIAWELC, 19-part RAR)
- **license**: freely released (repo has no LICENSE file; do not redistribute images)
- **official_splits**: train 15,863 / valid 6,101 / test 2,443; classes CR/PO/LP/ND = Difetto1/Difetto2/Difetto4/NoDifetto

## Splits

| split | items |
|---|---:|
| train | 15863 |
| valid | 6101 |
| test | 2443 |

## 分组泄漏（ref = train）

| 分组口径 | 总组数 | 划分 | 组数 | 命中 train 组 | 组泄漏率 | 图像泄漏率 |
|---|---:|---|---:|---:|---:|---:|
| radiograph | 109 | valid | 107 | 107 | 100.0% | 100.0% |
| radiograph | 109 | test | 108 | 108 | 100.0% | 100.0% |
| plate | 29 | valid | 27 | 27 | 100.0% | 100.0% |
| plate | 29 | test | 28 | 28 | 100.0% | 100.0% |

## 精确重复（sha256）

- 重复组 2443 个（4886 张），其中跨划分 2443 组
- train: 有跨划分重复 2443/15863（15.40%）
- valid: 有跨划分重复 0/6101（0.00%），与 train 字节相同 0.00%
- test: 有跨划分重复 2443/2443（100.00%），与 train 字节相同 100.00%

## 近重复（dHash，不同阈值）

| 阈值 T | 跨划分连通分量 | 跨划分连通图像 | valid 中与 train 连通 | test 中与 train 连通 | 最大连通组 |
|---:|---:|---:|---:|---:|---:|
| 4 | 3004 | 7615 | 18.9% | 100.0% | 709 |
| 6 | 3052 | 9238 | 29.0% | 100.0% | 1837 |
| 8 | 2859 | 11144 | 39.2% | 100.0% | 4160 |
| 10 | 2444 | 13678 | 50.8% | 100.0% | 7634 |
| 12 | 1822 | 16665 | 64.2% | 100.0% | 12096 |

最近邻（到 train 的最小汉明距离 ≤ T）占比（与 weldbench e1 同口径）：

- test: ≤4: 100.0%，≤6: 100.0%，≤8: 100.0%，≤10: 100.0%，≤12: 100.0%
- valid: ≤4: 18.4%，≤6: 27.9%，≤8: 37.8%，≤10: 49.1%，≤12: 61.9%

推荐分组规则 `union(radiograph, sha256, dhash<=8)`：2 组，最大组 24307 张，单张组 0 个，跨官方划分的组 2 个
