# 焊缝缺陷检测算法横向对比

生成时间：2026-12-10 03:20；评估口径：COCO 101 点插值 AP，单类 Defect（Test），速度为本机单图端到端延迟。

## 1. 数据协议

- 原始：2028 图 / {'train': 1619, 'valid': 283, 'test': 126}；家族 965 个。
- **official**：train: 1619 图 / 762 族；valid: 283 图 / 263 族；test: 126 图 / 120 族。跨划分家族重叠：{'train&valid': 110, 'train&test': 56, 'valid&test': 14}
- **families**：train: 1590 图 / 806 族；valid: 219 图 / 75 族；test: 219 图 / 84 族。跨划分家族重叠：{'train&valid': 0, 'train&test': 0, 'valid&test': 0}

> official 存在同族跨划分泄漏（用作泄漏效应度量）；families 为家族干净划分（主结果）。

## 2. 主结果（families 干净划分，Test）

| method | AP50 | AP50-95 | P | R | f1 | dice | ms/图 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| C-otsu | 0.000 | — | 0.002 | 0.032 | 0.003 | 0.046 | 32.120 |
| C-otsu_bg | 0.000 | — | 0.002 | 0.006 | 0.003 | 0.051 | 49.120 |
| C-sauvola | 0.001 | — | 0.007 | 0.058 | 0.013 | 0.083 | 62.530 |
| C-dog | 0.000 | — | 0.000 | 0.000 | 0.000 | 0.089 | 131.710 |
| C-tophat | 0.000 | — | 0.004 | 0.006 | 0.005 | 0.060 | 82.470 |
| C-roi_anom | 0.000 | — | 0.000 | 0.000 | 0.000 | 0.007 | 136.470 |
| yolo11n | 0.150 | 0.063 | 0.172 | 0.295 | 0.217 | — | 11.340 |
| yolov8n | 0.174 | 0.064 | 0.245 | 0.288 | 0.265 | — | 9.600 |
| yolo11s | 0.122 | 0.046 | 0.206 | 0.237 | 0.220 | — | 11.970 |
| yolov8s | 0.150 | 0.039 | 0.303 | 0.192 | 0.235 | — | 9.240 |

> 经典方法 AP 按连通域置信度排序；Dice 为像素级（预测掩膜 vs GT 框栅格化），仅经典方法计算。

## 3. 泄漏效应：official → families

| method | official | families | ΔAP(off−fam) |
|---:|---:|---:|---:|
| yolov8s | 0.402 | 0.150 | 0.252 |
| yolo11s | 0.292 | 0.122 | 0.170 |
| yolov8n | 0.336 | 0.174 | 0.162 |
| yolo11n | 0.244 | 0.150 | 0.093 |
| C-otsu_bg | 0.008 | 0.000 | 0.007 |
| C-dog | 0.000 | 0.000 | -0.000 |
| C-otsu | 0.000 | 0.000 | 0.000 |
| C-sauvola | 0.001 | 0.001 | 0.000 |
| C-tophat | 0.000 | 0.000 | 0.000 |
| C-roi_anom | 0.000 | 0.000 | 0.000 |

## 4. 速度（families/Test，单图端到端）

| method | device | ms | FPS |
|---:|---:|---:|---:|
| classical:otsu | CPU float32 | 32.120 | 31.100 |
| classical:otsu_bg | CPU float32 | 49.120 | 20.400 |
| classical:sauvola | CPU float32 | 62.530 | 16.000 |
| classical:dog | CPU float32 | 131.710 | 7.600 |
| classical:tophat | CPU float32 | 82.470 | 12.100 |
| classical:roi_anom | CPU float32 | 136.470 | 7.300 |
| deep:yolo11n | cuda:NVIDIA GeForce RTX 5070 Laptop GPU | 11.340 | 88.200 |
| deep:yolov8n | cuda:NVIDIA GeForce RTX 5070 Laptop GPU | 9.600 | 104.200 |
| deep:yolo11s | cuda:NVIDIA GeForce RTX 5070 Laptop GPU | 11.970 | 83.500 |
| deep:yolov8s | cuda:NVIDIA GeForce RTX 5070 Laptop GPU | 9.240 | 108.200 |

## 5. PR 曲线

![pr_families](figures/pr_families.png)

![pr_official](figures/pr_official.png)

## 6. 自动结论

- Test 上 Defect AP50 最高：**yolov8n**（0.1741）；F1 最高：**yolov8n**（0.2647）。
- 单图延迟最低：**deep:yolov8s**（9.24 ms）。
- 官方划分相对干净划分的平均 AP50 虚高：+0.068（逐方法见第 3 节）。

## 复现

```bash
cd experiments/detbench
.venv 内：pip install -r requirements.txt
python src/prepare_data.py --force
python src/classical.py --protocol both
python src/deep.py --protocol both
python src/bench.py
python src/pr_curves.py
python src/report.py
```
