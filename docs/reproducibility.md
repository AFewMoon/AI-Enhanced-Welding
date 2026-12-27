# 可复现性说明（硬件 / 环境 / 种子 / 数据校验 / 命令）

## 1. 环境

- 机器：Windows Laptop，**RTX 5070 Laptop 8 GB**，24 逻辑核，16 GB RAM（15.6 GB 可用）。
- Python 3.11.16，`.venv` 环境；完整包版本见根目录 `requirements-lock.txt`（51 个包）。
- 关键版本：`torch==2.11.0+cu128`、`torchvision==0.26.0+cu128`、`ultralytics==8.4.231`、`scikit-learn==1.9.1`、`pandas==3.1.2`、`numpy==2.4.6`、`pillow==13.0.0`、`matplotlib==3.11.2`。
- 说明：本 `.venv` 无 `pip` 模块；`requirements-lock.txt` 由 `importlib.metadata` 导出（`.tmp/freeze_env.py`）。重建环境用 `uv pip install -r requirements-lock.txt --index-url https://download.pytorch.org/whl/cu128`（torch/torchvision 需 cu128 源）。
- 网络：GitHub 走本地代理 `http://127.0.0.1:7890`；HF/MAW/Zenodo 已落盘，无需联网。

## 2. 数据集落盘与校验

| 数据集 | 路径 | 校验 |
|---|---|---|
| HF-OD | `data/raw/hf-welding-defect-od/snapshot` | 4,066 文件 / 104,134,178 B；train/valid/test=1,619/283/126；0 个 LFS 指针；CC0-1.0 |
| RIAWELC | `data/raw/riawelc/parts/RIAWELC_dataset.part01..19.rar`（467.9 MiB）→ `data/raw/riawelc/extracted/DB - Copy/` | 24,407 张 PNG（15,863/6,101/2,443）；按官方 `Dataset_partitioned` 分卷；**无 LICENSE，不再分发图像**；哈希缓存在 `experiments/leakbench/results/riawelc/file_hashes.json` |
| MAW | `data/raw/arc-welding/processed_asimow_dataset.csv` | 1.32 GB，MD5 `8245bfaa33d432341a2a9e7d4b4082b5`；209,185 行 × 403 列；68 run / 3 experiment；CC-BY-4.0 |
| weld-surface | `data/raw/weld-surface-defect-yolo/Final_Dataset_YOLO_Test.zip` | 5,936,906 B，md5 `d38507e847924cbda9fb007d89a6643e`；zip 内 90 张 test 图；CC-BY-4.0 |
| ResNet-18 权重 | `experiments/clsbench/models/resnet18-f37072fd.pth` | 46,830,571 B；torchvision `ResNet18_Weights.IMAGENET1K_V1` |

## 3. 种子表

| 实验 | 随机源 | 取值 |
|---|---|---|
| detbench（E3）seed0 | `C.SEED=20261209`（原 run 沿用） | seed=0 ↔ seed_value=20261209；新种子 seed=k（1–4）↔ 字面 k；bootstrap 种子 `C.SEED + seed` |
| detbench `random_item` 划分 | `make_random_split.py` | 划分种子 20261226；数量同 official（1,619/283/126） |
| detbench 训练确定性 | ultralytics `seed=seed_value(seed)` + `deterministic=True` | 4 模型 × official/families × seeds 0–4；random_item × seeds 0–2 |
| arcweld（E5）协议 A / B / run CV | `loader` 固定种子 0；深度训练 seeds 0–4；`make_run_folds(seed=0)` | 5 折同折同种子 |
| arcweld 替代 run 划分 | `protocol_matrix.make_run_split(seed=100..104)` | 5 次，8/8 run，按 experiment 分层 |
| arcweld 深度重复划分 | `deep_repeats.py` | 5 划分 × 4 模型 × 1 seed（seed 0） |
| clsbench（E4）特征 | 无随机（ImageNet 权重冻结，Resize 224×224） | — |
| clsbench 探针 | LR lbfgs（确定性最优，`random_state=0`）；组级划分 seed ∈ {0,1,2}；bootstrap seed 0（400 次） | 5 折 × 3 种子 × 2 协议（radiograph / plate） |
| E2 盲评抽样 | `make_annotation.py` seed 20261226 | 每数据集每 dHash 距离箱 40 对（共 400 对） |

## 4. 一键命令（工作目录为项目根）

```powershell
$py = ".\.venv\Scripts\python.exe"
# E1 跨数据集审计（4 数据集，约 3 min；RIAWELC 首次哈希 ~2 min，有缓存）
cd experiments\leakbench\src; & ..\..\..\$py run_all.py; & ..\..\..\$py make_cards.py; & ..\..\..\$py make_fig_matrix.py
# E7 冒烟自检（不重训；校验全部结果文件+关键字段并重出 fig10/fig9，约 10 s）
cd ..\..\..; & $py experiments\leakbench\src\smoke_check.py   # 34/34 PASS 即通过
# E2 盲评统计（ruler 效度）
& $py experiments\leakbench\src\score_annotation.py; & $py experiments\leakbench\src\annot_breakdown.py
# E3 HF 检测（全量约 20+ GPU·h；--resume 只补 deep.csv 中缺失的 (protocol,model,seed)）
cd ..\..\detbench\src
& ..\..\..\$py deep.py --models yolo11n yolov8n yolo11s yolov8s --protocol both --seeds 1,2,3,4 --epochs 30 --resume
& ..\..\..\$py deep.py --models yolo11n yolov8n yolo11s yolov8s --protocol random_item --seeds 0,1,2 --epochs 30 --resume
& ..\..\..\$py analyze_seeds.py
# E4 RIAWELC 分类反事实（特征已缓存 ~150 s GPU；探针 ~5 min CPU）
cd ..\..\clsbench\src; & ..\..\..\$py features.py; & ..\..\..\$py probe.py
# E5 MAW 协议矩阵（CPU 部分 ~12 min；深度重复划分 ~35 min GPU；汇总秒级）
cd ..\..\arcweld\src
& ..\..\..\$py protocol_matrix.py --part both
& ..\..\..\$py deep_repeats.py --part repeated
& ..\..\..\$py deep_repeats.py --part protocol_b --b-seeds 0
& ..\..\..\$py protocol_matrix_summary.py
```

## 5. 时长参考（RTX 5070 Laptop 8 GB，空闲 GPU）

| 步骤 | 耗时 |
|---|---:|
| leakbench 四数据集审计（含 RIAWELC 24,407 图 sha256+dHash） | ~2.5 min（哈希缓存后 <10 s） |
| E3 单个 YOLO run（30 epoch，640，batch 8/16） | yolo11n ~14 min；yolov8n ~14 min；yolo11s ~20 min；yolov8s ~19 min（实测 `seconds_total` 见 `deep.csv`） |
| E4 ResNet-18 特征提取 24,407 张（batch 128） | 148 s（与 YOLO 共享 GPU 时） |
| E4 探针（2 官方拟合 + 3 seed×5 折×2 协议 + bootstrap） | ~3–5 min CPU（4 线程） |
| E5 CPU 协议矩阵（5 折 CV + 5 次替代划分，logreg+HGB） | ~12 min（OMP 4 线程） |
| E5 深度重复划分（5 划分 × 4 模型 × 12 epoch） | 约 35 min（与 YOLO 共享 GPU 时变慢 2–4×） |

## 6. 已知运行注意事项

- **不要在 E3 GPU 训练时并发跑其它 GPU 任务或高 CPU 线程数的 HGB**：会把 YOLO 从 ~3.2 it/s 拖到 1.0–1.4 it/s（实测）。CPU 任务用 `OMP_NUM_THREADS=4` 限制。
- `deep.py` 从 `experiments/detbench/src` 目录运行（相对路径解析）；`--epochs 30` 必须显式给（默认配置为 50，seed0 原 run 是 30）。
- 已有权重/结果都在 `experiments/*/results/` 与 `experiments/detbench/runs/`，可断点续跑；E3 用 `--resume` 跳过 `deep.csv` 已完成的三元组 (protocol, model, seed)。
- E3 训练结束后应视觉核对 `deep.csv` 每个 (model, protocol) 的 seed 数（official/families 各 5、random_item 各 3）后再跑 `analyze_seeds.py`。