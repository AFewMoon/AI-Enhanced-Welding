# detbench — 焊缝缺陷检测算法横向对比

一套可复现的本地基准：在**同一份 640×640 YOLO 标注数据**上，对比 6 种经典图像处理基线
与 4 个深度学习检测器（外加 2 个可选大模型），统一报告 **准确度（AP / P-R / F1）**、**速度（单图延迟 / FPS）**，
并量化**同源泄漏**对指标的影响（official 划分 vs 家族干净划分）。

数据来源：`data/raw/hf-welding-defect-od/snapshot`（HuggingFace `weld-defect-od`，
Roboflow 导出，3 类：Bad Weld / Good Weld / Defect）。**本目录只读原始数据**，所有产物写入
`data/processed/weld-od/`、`experiments/detbench/{runs,results,weights}/`。

## 1. 目录

```
experiments/detbench/
├── requirements.txt      # torch cu128 + ultralytics + numpy/pillow
├── README.md
└── src/
    ├── common.py         # 路径、短路径工具、家族名、CSV/JSON、dHash
    ├── prepare_data.py   # 数据审计 + official/families 两套划分
    ├── eval.py           # COCO 101 点 AP、P-R/F1、家族 bootstrap
    ├── classical.py      # C1–C6 经典基线
    ├── deep.py           # D1–D6 深度检测器（训练/预测/评估）
    ├── bench.py          # 速度基准
    ├── pr_curves.py      # PR 曲线图
    ├── report.py         # 汇总 Markdown 报告
    └── run_all.py        # 一键编排
```

## 2. 数据协议

| 协议 | 含义 | 用途 |
|---|---|---|
| `official` | 原 Roboflow 的 train/valid/test（1,619/283/126 图） | 体现“同源近重复泄漏”时的虚高指标 |
| `families` | 按**拍摄家族**（去 `.rf.<hash>`、后缀归一）做**家族级** 8:2 划分（train:valid:test ≈ 78:11:11 图数）；跨族近重复（sha256/dHash）先并组，保证同族同进同出 | 主结果，更接近真实泛化 |

两套协议共用同一批 2,028 张图，仅 split 不同；处理后统一短名
`{protocol}_{split}_{i:05d}.jpg/.txt`，避免 Windows 260 字符路径问题。

泄漏对比：同一模型分别 train/eval 于两套协议，**ΔAP = official − families**，
Δ 越大说明“看起来更好”越多来自同源泄漏。

## 3. 评估口径

- 主指标：**单类 Defect** 在 Test 上的 COCO **AP@[.50:.95]** 与 **AP50**（101 点插值）。
- 辅助：P/R/F1（在 Test 的 PR 曲线上取 F1 最优的全局置信度阈值，各方法同法），
  经典方法额外给像素级 Dice（预测掩膜 vs GT 框栅格化）。
- 置信区间：以**家族**为重采样单位、200 次 bootstrap 的 AP50 95% CI。
- 速度：单图端到端（经典含 CPU 解码+处理；深度为 GPU 上含前/后处理，`torch.cuda.synchronize`
  后计时），30 张图取中位数；同时报告 FPS。

## 4. 算法矩阵

**经典（C）：** Otsu（C1，明/暗极性）、背景校正 Otsu（C2）、Sauvola 自适应（C3）、
DoG（C4）、Top-hat（C5）、ROI 内局部异常（C6：Otsu 取亮焊缝带 → 闭运算 → 最大连通域 →
外扩 12px，带内做 k×σ 的暗/亮双向扣分，dark/bright 两极性各一组参数）。
参数在对应协议 valid 上按 Defect AP50 选，test 冻结。

**深度（D）：** YOLO11n（D1）、YOLO11s（D2）、YOLOv8n（D3）、YOLOv8s（D4）、
RT-DETR-L（D5，Ultralytics 发行版）、Faster R-CNN ResNet50-FPN-v2（D6，torchvision，
按项目内数据适配 3 类、迁移学习头）。YOLO 30 epochs（RT-DETR 50、FRCNN 30 为可选扩展，不计入主表）；两套协议各训一次。

## 5. 运行

```bash
# 1) 依赖（在仓库 .venv 中；torch 需 cu128 轮子，见 requirements.txt 注释）
pip install -r experiments/detbench/requirements.txt

# 2) 数据（--force 重建；约 1–2 分钟）
python experiments/detbench/src/prepare_data.py --force

# 3) 经典基线（两套协议，约 5–15 分钟）
python experiments/detbench/src/classical.py --protocol both

# 4) 深度基线（4 模型 × 2 协议 × 30 epochs；RTX 5070 Laptop 约 7–10 小时）
python experiments/detbench/src/deep.py --protocol both --models yolo11n yolov8n yolo11s yolov8s --epochs 30

# 5) 速度 + PR 曲线 + 报告
python experiments/detbench/src/bench.py --n 60
python experiments/detbench/src/pr_curves.py
python experiments/detbench/src/report.py
```

`run_all.py --steps data,classical,deep,speed,pr,report` 可一键串行。

## 6. 产物

- `data/processed/weld-od/{official,families}/`：`data.yaml`、`train|valid|test/{images,labels}/`。
- `data/processed/weld-od/manifest.csv`：原始路径 ↔ 处理后文件名 ↔ 协议/split/家族/sha256/dHash。
- `data/processed/weld-od/split_audit.json`：每协议图数、族数、类别框数、跨划分家族重叠。
- `experiments/detbench/runs/<model>/<protocol>/`：Ultralytics 训练目录或 `frcnn.pt` + `train_meta.json`。
- `experiments/detbench/results/predictions/<protocol>/<method>.json`：Test 预测（Defect 单类）。
- `experiments/detbench/results/{classical,deep,speed}.csv`：指标/速度明细。
- `experiments/detbench/results/DETECTION_BENCHMARK.md`：自动生成对比报告（含泄漏差值表与自动结论）。
- [`RESULTS.md`](RESULTS.md)：**最终报告**（结论、机制分析、复现步骤与产物清单）。

## 7. 组会材料

- `talks/2026-12-group-meeting/`：14 页组会报告（`焊缝缺陷检测基准-组会报告.pptx`，由 `deck.pptd` 工程构建）+
  `speech-script.md`（逐页口播，实测约 14 分钟）+ `fact-check.md`（数字—页码核对表）+ `fact_recheck.py`（只读复算脚本）。
- 报告图由 `src/talk_figs.py` 生成到 `results/figures/talk_*.png`，改数据后重跑该脚本、再重新构建 deck 即可。

## 8. 注意

- **单 seed、单卡、测试集小（families/test 219 图、official/test 126 图）**：结论应结合 bootstrap CI 解读，
  不宣称 SOTA；目标是“相同数据、相同划分下的相对排序”。
- 经典方法只检测 Defect 一类（Bad Weld 常与 Defect 重叠），分类能力不在本基准范围。
- RT-DETR-L / Faster R-CNN 显存与算力开销显著高于 YOLO-n，速度表会如实反映。
- 数据集许可证以 HuggingFace 仓库标注为准；本目录不重新分发数据。
