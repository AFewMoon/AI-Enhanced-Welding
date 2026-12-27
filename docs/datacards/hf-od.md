# Data Card — HF welding-defect-od（Hugging Face welding-defect-object-detection）

## 1. 基本信息

| 项 | 内容 |
|---|---|
| 任务 / 模态 | 3 类目标检测（Bad Weld / Good Weld / Defect），JPG + YOLO txt + COCO json |
| 规模 | 2,028 图（train 1,619 / valid 283 / test 126）；标注框 4,583 / 802 / 301 |
| 来源 | https://huggingface.co/datasets/rikkarth/welding-defect-object-detection （镜像 l985215117/…） |
| 本地落盘 | `data/raw/hf-welding-defect-od/snapshot`（4,066 文件，104,134,178 B，0 个 LFS 指针残留） |
| 许可 | **CC0-1.0**（可再分发，须保持来源引用） |
| 采集与标注 | Roboflow 导出；文件名带 `.rf.<hash>` 后缀（Roboflow 重命名/增广痕迹），原始采集与标注流程未随数据发布 |

## 2. 组成与预处理

- 2,028 个训练/验证/测试图像与标签一一对应（train/valid/test = 1,619/283/126；标签 2,028；快照共 4,066 个文件）；COCO 标注与 README 声明的 4,583 / 802 / 301 一致。
- 预处理脚本与划分生成：`experiments/detbench/src/prepare_data.py`；划分审计 `data/processed/weld-od/split_audit.json`。

## 3. 审计结果（leakbench, E1；见 `experiments/leakbench/results/leak_cards/hf-od.md`）

| 口径 | valid | test |
|---|---:|---:|
| 精确重复（sha256，与 train 字节相同） | 0.71% | 0.79% |
| dHash≤8 最近邻 train | 53.7% | 57.1% |
| family_fine 图级泄漏 | 38.9% | 45.2% |
| family_coarse 图级泄漏（回归 e1） | **81.6%** | **78.6%** |
| family_coarse 组泄漏（回归 e1） | 60.4% | 57.6% |

- 全库 family_fine 965 组 / family_coarse 299 组；精确重复 6 组 12 张（跨划分 4 组）；dHash≤8 跨划分连通 174 分量 / 676 图，最大连通组 72 张。
- **推荐分组**：`union(family_fine, sha256, dHash<=8)` → 684 组（最大 125 张、单张组 196 个、跨官方划分 179 组）。`families` 协议即按此合并到组级、再做分组划分（`experiments/detbench/src/prepare_data.py`）。

## 4. 用途与已知问题

- 用途：焊缝缺陷检测的泄漏审计 + 反事实重划分基准（E3：official vs families vs random_item × 4 YOLO × 5/3 seeds）。
- 已知问题：① Roboflow 增广/重命名使同一源图的多个变体散落在不同官方划分（家族泄漏 45–79%）；② 少量字节级精确重复跨划分；③ 近重复与家族高度重叠但阈值需人工校准（E2：T=8 高精度低召回，P 0.90 / R 0.55）。

## 5. 许可与维护

- CC0-1.0，可自由再分发；引用原 Hugging Face 仓库页面与本文审计结果。
- 维护：数据集本身无官方维护计划（Roboflow 导出版本）；本仓库仅维护处理脚本与审计哈希。