# Leak card — weld-surface-defect-yolo

- **title**: Weld Surface Defect Detection Dataset (YOLO; Roboflow test export)
- **source**: data/raw/weld-surface-defect-yolo/Final_Dataset_YOLO_Test.zip
- **license**: CC-BY-4.0 (Zenodo 17402019)
- **official_splits**: single split only (test); no train/valid released -> no cross-split leakage computable

## Splits

| split | items |
|---|---:|
| test | 90 |

## 分组泄漏（ref = train）

| 分组口径 | 总组数 | 划分 | 组数 | 命中 train 组 | 组泄漏率 | 图像泄漏率 |
|---|---:|---|---:|---:|---:|---:|

## 精确重复（sha256）

- 重复组 0 个（0 张），其中跨划分 0 组
- test: 有跨划分重复 0/90（0.00%）

## 近重复（dHash，不同阈值）

| 阈值 T | 跨划分连通分量 | 跨划分连通图像 | valid 中与 train 连通 | test 中与 train 连通 | 最大连通组 |
|---:|---:|---:|---:|---:|---:|
| 4 | 0 | 0 | — | — | 1 |
| 6 | 0 | 0 | — | — | 1 |
| 8 | 0 | 0 | — | — | 1 |
| 10 | 0 | 0 | — | — | 1 |
| 12 | 0 | 0 | — | — | 1 |

推荐分组规则 `union(family_fine, sha256, dhash<=8)`：53 组，最大组 5 张，单张组 27 个，跨官方划分的组 0 个
