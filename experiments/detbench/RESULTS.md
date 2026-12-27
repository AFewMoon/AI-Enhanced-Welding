# 焊缝缺陷检测：多算法 / 多协议 / 多维度对比（本地实测）

> 运行环境：Windows + Python 3.11 venv，NVIDIA GeForce RTX 5070 Laptop GPU（8 GB，CUDA 12.8 / torch 2.11.0+cu128），Ultralytics 8.4.231。
> 全部数字均由本仓库 `experiments/detbench` 流水线在本机跑出，可一键复现（见文末）。
> 自动生成的原始报告见 [`results/DETECTION_BENCHMARK.md`](results/DETECTION_BENCHMARK.md)；机器可读结果见 `results/deep.csv`、`results/classical.csv`、`results/speed.csv`。

## 0. 结论先行

| 维度 | 赢家 | 要点 |
|---|---|---|
| 检测精度（干净划分） | **yolov8n** | Test AP50 **0.174**（95% CI 0.120–0.261），F1 0.265；yolo11n 0.150 紧随其后 |
| 类别混淆 | Deep > 经典 | 3 类验证集上 YOLO 的 Defect mAP50 ≈ 0.11–0.45；经典方法全部 0 |
| 速度 | **yolov8s / yolov8n** | GPU 单图 **9.2 / 9.6 ms（≈104–108 FPS）**；经典方法 CPU 32–137 ms（7–31 FPS） |
| 官方划分可信度 | ❌ 不可信 | 同来源家族跨划分泄漏，使 AP50 虚高 **+0.09～+0.25**，且模型排序反转 |

两个最重要的发现：

1. **官方划分（train/valid/test 原样）严重泄漏**：同一视频/同一焊缝的不同帧被拆进不同划分，模型"记住"了测试图。official 上 yolov8s AP50 高达 0.402，换成按家族（来源）干净划分后只有 0.150，**排序也从 yolov8s 最好变成 yolov8n 最好**。做选型或汇报结论时必须用 families 协议。
2. **经典图像处理算法在此数据集上 AP≈0 并非实现错误，而是任务形态不匹配**：GT 标注的是"缺陷区域"（长条形焊缝段，约 40×200 px），经典阈值/边缘方法输出的是"气孔级小框"；像素级 Dice 仍有 0.05–0.09，说明它们"看到了"缺陷像素，却无法把像素聚合成与 GT 匹配的区域框（最大 IoU 均值仅 0.11，>0.5 的 GT 仅 4.5%）。可视化对比见 `results/figures/classical_vs_gt.jpg`。

---

## 1. 数据与评估协议

### 1.1 数据集

- 来源：`data/raw/hf-welding-defect-od`（HuggingFace 数据集 `MELELUDIN/welding_defect_detection`，YOLO 格式，3 类）。
- 原始规模：**2028 图**（train 1619 / valid 283 / test 126），965 个"家族"（filename 前缀，代表同一来源/视频的帧组）。

真实标注计数（processed labels）：

| 协议 | 划分 | 图数 | 族数 | Bad Weld(0) | Good Weld(1) | Defect(2) |
|---|---|---:|---:|---:|---:|---:|
| official | train | 1619 | 762 | 1089 | 1896 | 1598 |
| official | valid | 283 | 263 | 194 | 335 | 273 |
| official | test | 126 | 120 | 95 | 117 | 89 |
| families | train | 1590 | 806 | 1189 | 1994 | 1660 |
| families | valid | 219 | 75 | 95 | 180 | 144 |
| families | test | 219 | 84 | 94 | 174 | 156 |

> `families` 从 official 的三个划分中取并集后按族 8:2 重划（族不跨划分），因此规模更大且无重叠。

### 1.2 两种协议

- **official**：沿用官方 train/valid/test，仅作"泄漏效应"参照。
- **families**：族级干净划分，作为**主结果**。

两个协议都只在 **valid** 上按 Defect mAP50 调参/选 epoch，**test 只用于最终报告**；test 上的置信度阈值 conf 同样只由 valid 选出（不碰 test）。

### 1.3 指标

- 主指标：**单类 Defect 的 COCO 101 点插值 AP50 / AP50-95 / P / R / F1 @ conf\* / F1\***；`AP50` 带 500 次按族 bootstrap 的 95% CI。
- 补充：经典方法另算**像素级 Dice**（预测掩膜 vs GT 框栅格化），衡量"像素定位能力"。
- 采用单类 Defect 评估，是因为 GT 中 83% 的 Bad/Good 框由数据生成机制填充；Bad/Good 检测质量另用 3 类验证集 mAP50 单独报告（表中 `val_map50`，macro over 3 classes）。

---

## 2. 方法清单

| 代号 | 方法 | 关键设计 | 状态 |
|---|---|---|---|
| C1 | Otsu 全局阈值 | dark 焊渣/孔隙，形态学清理后连通域→框 | ✅ |
| C2 | Otsu + 背景归一 | 减去中值背景（win 51/151）再阈值 | ✅ |
| C3 | Sauvola 局部阈值 | k∈{0.1,0.3}，win∈{51,101,151} | ✅ |
| C4 | DoG 斑点检测 | σ∈{1.5,2,3}，k∈{1.5,2,2.5} | ✅ |
| C5 | Top-hat 白/黑帽 | radius∈{7,15} | ✅ |
| C6 | 焊道 ROI 自适应异常 | 先定位高亮焊道 ROI（Otsu+闭运算+最大连通域），ROI 内局部阈值异常 | ✅ |
| D1 | YOLO11n | 2.6 M 参数，640²，30 epoch，batch 16 | ✅ |
| D2 | YOLOv8n | 3.2 M 参数，30 epoch，batch 16 | ✅ |
| D3 | YOLO11s | 9.4 M 参数，30 epoch，batch 8 | ✅ |
| D4 | YOLOv8s | 11.2 M 参数，30 epoch，batch 8 | ✅ |

训练：AdamW + 余弦退火、AMP、imgsz=640、cache=ram、workers=0（Windows 多进程在沙箱下受限，已用 SerialPool 插件规避），从 YOLO 官方预训练权重初始化（26 类 COCO → 自动改 3 类头）。

---

## 3. 主结果（families 干净划分，Test）

| method | AP50 | 95% CI | AP50-95 | P | R | F1 | Dice | 备注 |
|---|---:|---|---:|---:|---:|---:|---:|---|
| C-otsu | 0.0001 | — | — | 0.002 | 0.032 | 0.003 | 0.046 | |
| C-otsu_bg | 0.0001 | — | — | 0.002 | 0.006 | 0.003 | 0.051 | |
| C-sauvola | 0.0011 | — | — | 0.007 | 0.058 | 0.013 | **0.083** | 经典最优 |
| C-dog | 0.0004 | — | — | 0.000 | 0.000 | 0.000 | **0.089** | Dice 最高但无框 |
| C-tophat | 0.0001 | — | — | 0.005 | 0.006 | 0.005 | 0.060 | |
| C-roi_anom | 0.0000 | — | — | 0.000 | 0.000 | 0.000 | 0.007 | |
| **yolov8n** | **0.174** | 0.120–0.261 | 0.064 | 0.245 | 0.289 | **0.265** | — | 综合最优 |
| yolo11n | 0.150 | 0.104–0.213 | **0.063** | 0.172 | **0.295** | 0.218 | — | 最小模型 |
| yolov8s | 0.150 | 0.087–0.218 | 0.039 | **0.303** | 0.192 | 0.235 | — | 精度阈值高、召回低 |
| yolo11s | 0.122 | 0.075–0.180 | 0.046 | 0.206 | 0.237 | 0.220 | — | |

3 类验证集 mAP50（训练时验证口径，Defect 之外也含 Bad/Good）与 Test 单类 AP50 是不同聚合方式，不要横向比较：

| method | val mAP50(3类) official / families | test AP50(Defect) official / families |
|---|---:|---:|
| yolov8n | 0.4515 / 0.1141 | 0.3361 / 0.1741 |
| yolo11n | 0.3883 / 0.1140 | 0.2436 / 0.1502 |
| yolov8s | 0.4388 / 0.0888 | 0.4018 / 0.1499 |
| yolo11s | 0.3806 / 0.0619 | 0.2919 / 0.1223 |

关键观察：

- **干净划分下最好的模型是 yolov8n（AP50 0.174）**，与 yolo11n 差异在 CI 重叠范围内；两个 "s" 模型没有再涨，反而 yolov8s 的召回明显下降（0.192）——小数据集（~1600 训练图）上大模型更容易过拟合。
- 所有 YOLO 的 **AP50-95 都只有 0.04–0.064**，说明**框位置/尺寸精度仍是主要瓶颈**（缺陷边界模糊、区域大小不一）。
- 经典方法 F1 与 Dice 均处于"随机到弱相关"水平；`C-dog` 的 Dice 0.089 最高但一个有效框都没有——像素检测与"框级检测"是两回事。

![PR curves families](results/figures/pr_families.png)

---

## 4. 泄漏效应：official vs families

| method | official AP50 | families AP50 | ΔAP（official − families） |
|---|---:|---:|---:|
| yolov8s | 0.402 | 0.150 | **+0.252** |
| yolo11s | 0.292 | 0.122 | **+0.170** |
| yolov8n | 0.336 | 0.174 | **+0.162** |
| yolo11n | 0.244 | 0.150 | **+0.093** |
| C-sauvola | 0.0011 | 0.0011 | 0.000 |
| C-otsu / otsu_bg / dog / tophat / roi | ≤0.0076 | ≤0.0004 | ≈0 |

- 泄漏量随模型容量增大而增大（yolov8s 虚高 63%），符合"记忆"机制。
- 排序反转：official → yolov8s 最优；families → yolov8n 最优。**任何基于 official 选型的结论都不可靠。**

---

## 5. 速度（单图端到端，median of 60 图；GPU 含 CUDA synchronize）

| method | device | ms/图 | FPS |
|---|---|---:|---:|
| classical:otsu | CPU float32 | 32.1 | 31 |
| classical:otsu_bg | CPU | 49.1 | 20 |
| classical:sauvola | CPU | 62.5 | 16 |
| classical:tophat | CPU | 82.5 | 12 |
| classical:dog | CPU | 131.7 | 7.6 |
| classical:roi_anom | CPU | 136.5 | 7.3 |
| **deep:yolov8s** | RTX 5070 Laptop | **9.24** | **108** |
| deep:yolov8n | GPU | 9.60 | 104 |
| deep:yolo11n | GPU | 11.34 | 88 |
| deep:yolo11s | GPU | 11.97 | 83.5 |

> 说明：单图端到端 = 读图 + 预处理 + 前向 + NMS + 反算坐标。经典方法里 roi_anom 最慢（全局 Otsu + 形态学 + 窗口统计）；dog 次之（多次高斯模糊）。训练期间的 `deep.csv.ms_median`（如 yolo11n 61 ms）受 CPU 训练争用影响，不作为速度结论，以本表为准。

---

## 6. 为什么经典方法 AP≈0：机制分析

1. **标注粒度不同**：GT 是"区域级"（整段焊缝缺陷区，长条形），经典方法输出"像素/斑点级"（单个气孔）。families/test 上预测框与 GT 的最大 IoU **均值 0.11**、IoU>0.5 的 GT 仅 **4.5%**——框本身没错位，是**大小/形状**不匹配。
2. **焊道与背景对比度低**：视觉检查（`diag_cls.jpg`）显示 GT 覆盖的是焊道两侧的飞溅/成型不规则区，而非单纯"暗孔"；全局/局部阈值会把大片反光背景也吞进掩膜（otsu 平均 mask 像素 27 万/41 万，即 65% 判前景），BBox 被背景主导。
3. **无法聚合**：把连通域按 close_r=15 合并成区域框的尝试反而让 AP 更差（每图并成一个巨框），说明仅靠形态学无法还原 GT 的区域级标注语义。
4. 这提示：**若生产端需要"缺陷是否发生 + 位置区域"，应当用深度学习检测/分割；若只需"像素级异常点"，经典方法 Dice 0.05–0.09 只能算弱信号。** 结论与 `run_all.py` 输出的自动报告一致。

![classical vs GT](results/figures/classical_vs_gt.jpg)

---

## 7. 复现

```bash
cd experiments/detbench
# 依赖：Python 3.11 venv（torch cu128、ultralytics 8.4.231；无 RTX50 系 GPU 请改装 CPU 版）
python src/prepare_data.py --force      # 生成 data/processed 两协议
python src/classical.py --protocol both # 6 算法 × 2 协议，写 classical.csv
python src/deep.py --protocol both --models yolo11n yolov8n yolo11s yolov8s --epochs 30
python src/bench.py --n 60              # 速度，写 speed.csv
python src/pr_curves.py --protocol families
python src/pr_curves.py --protocol official
python src/report.py                    # 生成 results/DETECTION_BENCHMARK.md
```

本机实际耗时：8 个 YOLO run（30 epoch，含评测）约 **4.3 h GPU**（`deep.csv.seconds_total` 求和 ≈ 15,471 s，不含排队）；经典 12 组约 **40 min CPU**；速度基准 < 5 min。

### 产物清单

| 文件 | 内容 |
|---|---|
| `results/deep.csv` | 8 个 YOLO run 的全部指标（含 CI、秒数） |
| `results/classical.csv` | 12 组经典方法指标 + Dice |
| `results/speed.csv` | 10 个方法的速度 |
| `results/figures/pr_families.png` | 干净划分 PR 曲线（10 条） |
| `results/figures/pr_official.png` | 官方划分 PR 曲线 |
| `results/figures/classical_vs_gt.jpg` | 经典失效机制可视化 |
| `results/DETECTION_BENCHMARK.md` | 自动生成报告 |
| `runs/<model>/<protocol>/train/` | 各次训练的 ultralytics 日志与权重 |

---

## 8. 局限与下一步

- **绝对精度低**（AP50 ≤0.18）是数据集本身难度 + 标注粒度导致，不是这次实现的目标；若要提升：更高分辨率（1280）、更久训练（100+ epoch）、基于缺陷区域的分割/分类任务、或针对 Bad/Good/Defect 三分类而非单类检测。
- official 协议的泄漏对经典方法无影响（无学习），只影响深度模型；families 的训练/验证图数（1590/219）小于 official，小数据效应需在报告结论中保留。
- C6（ROI 自适应）在四组配置下仍无有效框，说明"先找焊道再找缺陷"的经典路线在该数据集上同样受限于区域标注语义，而非实现细节。
- 复现需 `YOLO_CONFIG_DIR` 指向可写目录（脚本已内置），且在 Windows 上必须 `workers=0`。
