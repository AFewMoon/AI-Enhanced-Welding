# leakbench — 跨数据集划分泄漏审计工具箱

统一口径审计公开焊接/材料数据集的**跨划分泄漏**：同源家族（文件名/元数据）、精确重复（sha256）、
近重复（dHash，多阈值）、run/批次分组。无 GPU 依赖（numpy + Pillow + pandas）。

## 目录

```
src/
  core.py             审计核心：sha256、dHash 并查集（4/6/8/10/12）、最近邻占比、推荐分组
  adapters.py         图像数据集适配器：hf-od、weld-surface、riawelc
  maw.py              Metal Arc Welding：官方 run 划分 vs 随机 cycle 划分（10 seeds）
  run_all.py          一键入口：--datasets hf-od weld-surface maw riawelc
  make_annotation.py  生成 dHash 阈值盲评包（HTML + 缩略图 + manifest.json）
  score_annotation.py 人工答案 → 阈值 precision/recall/F1
results/
  cross_audit.json    跨数据集汇总
  <dataset>/audit.json  逐数据集明细
  annotation_validity.json  盲评校准结果（等人工标注）
annotation/           盲评界面（index.html）与 manifest
```

## 口径

- **family_fine**：文件名去掉 `.rf.<hash>` 与结尾 `_jpg/_jpeg/_png`（detbench 的 `family_of`）。
- **family_coarse**：去掉 `.rf.<hash>` 后取前两段 `_`（weldbench e1 的 `family`）。
- **item_leak_rate**（ref=train）：某划分里，所属分组也出现在 train 的图像占比。
- **dHash nearest**：到 train 的最小汉明距离 ≤ T 的样本占比（与 e1 同义）。
- **recommended groups**：union(family_fine, sha256, dHash≤8) 连通组。

## 运行

```powershell
cd experiments\leakbench\src
..\..\..\.venv\Scripts\python.exe run_all.py --datasets hf-od weld-surface maw
```

复现校验（HF OD 与 `weldbench/results/e1.json` 一致）：
- valid: family_coarse group leak 0.604 / item leak 0.8163；test: 0.5763 / 0.7857
- dHash≤8 nearest: valid 0.5371 / test 0.5714

## 关键结果（2026-12-26 首次审计）

| 数据集 | 划分 | 泄漏口径 | 结果 |
|---|---|---|---|
| hf-welding-defect-od (2,028 图) | official train/valid/test | family_fine item leak (valid/test) | 38.87% / 45.24% |
| | | family_coarse item leak (valid/test) | 81.63% / 78.57% |
| | | dHash≤8 nearest-train (valid/test) | 53.71% / 57.14% |
| | | exact sha 跨划分 (valid/test) | 0.71% / 0.79% |
| metal-arc-welding (209,185 cycles, 68 runs) | official run split | test item leak (run in train) | 0% (0/8 runs) |
| | random cycle split (10 seeds) | test cycles whose run in train | 100% (mean of 10 seeds) |
| weld-surface-defect-yolo (90 图) | 仅单一 test 划分 | — | 无法计算跨划分泄漏；family_fine 53 组，无 dHash≤8 近重复 |

> 许可提醒：HF OD 为 CC0-1.0；MAW 为 CC-BY-4.0；weld-surface 为 CC-BY-4.0；
> RIAWELC 未给 LICENSE（只发布划分 ID/哈希，不再分发图像）。