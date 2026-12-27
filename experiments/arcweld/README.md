# arcweld — Metal Arc Welding 数据核验与质量分类基线

Metal Arc Welding（Zenodo `10017718` v2）。本目录把「下载 → 校验 → 审计 → 双协议基线 →
小参数量深度网络对照 → 出图」整条链路跑通，供后续时序建模与跨数据集迁移复用。

## 快速开始

```bash
# 1) 下载 1.32 GB 预处理 CSV（4 段 Range 续传，幂等，约 10 分钟）
.venv/Scripts/python.exe experiments/arcweld/src/fetch.py
.venv/Scripts/python.exe experiments/arcweld/src/fetch.py --verify   # 只校验

# 2) 审计（约 20 秒）
cd experiments/arcweld && ../../.venv/Scripts/python.exe src/audit.py

# 3) 双协议基线（CPU 单线程 + GPU CNN，约 15–25 分钟）
cd experiments/arcweld && OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  ../../.venv/Scripts/python.exe src/baseline.py

# 4) 出图（秒级）
cd experiments/arcweld && ../../.venv/Scripts/python.exe src/figures.py

# 5) 小参数量深度网络（可选：协议 A + 5 折 run CV，约 76 分钟；--quick 约 75 秒）
cd experiments/arcweld && ../../.venv/Scripts/python.exe src/deep.py --folds 5
cd experiments/arcweld && ../../.venv/Scripts/python.exe src/figures_deep.py
```

`src/run_all.py` 串起 1–4 步并强制 `OMP_NUM_THREADS=1`；`src/run_all.py --skip-fetch` 可跳过下载。

## 脚本

| 文件 | 作用 | 产物 |
| --- | --- | --- |
| `src/fetch.py` | Zenodo 下载 + MD5/SHA-256 校验（4 段 Range、断点续传、退避重试） | `data/raw/metal-arc-welding/processed_asimow_dataset.csv` |
| `src/loader.py` | 读 CSV、特征列常量、官方 val/test run ID、文件哈希 | — |
| `src/audit.py` | 形状/列结构/标签分布/run 划分/NaN/重复行/官方划分比对 | `results/audit.json`、`figures/fig1#fig2` |
| `src/baseline.py` | 协议 A（官方 run 级）vs 协议 B（随机 cycle 级）四模型基线 | `results/baseline.json` |
| `src/figures.py` | 协议对比、混淆矩阵 | `figures/fig3`、`figures/fig4` |
| `src/deep.py` | TCN / tiny Transformer / ResNet-1D：协议 A（5 seed）+ 5 折 run CV | `results/deep.json` |
| `src/figures_deep.py` | 参数效率、CV 逐折分布 | `figures/fig5`、`figures/fig6` |

## 数据要点（详见 `results/audit.json`）

- 209,185 行 × 403 列；标签 `-1` 未标注 112,777、`0` 不良 49,742、`1` 良好 46,666。
- 68 个焊接 run（experiment 1/2/3 分别为 24/13/31 个）。
- 官方划分：val 8 run（标注 10,614 条）、test 8 run（标注 11,062 条）、其余 52 run 训练。
- 无 NaN/inf、无完全重复行；与 README 有两处偏差（`label`→`labels`、文件名），已记入 `catalog/datasets.yaml`。

## 基线结果（test，阈值 0.5）

| 模型 | A macro-F1 | A bal.acc | B macro-F1 | B bal.acc |
| --- | ---: | ---: | ---: | ---: |
| majority | 0.2929 | 0.5000 | 0.3403 | 0.5000 |
| logistic reg. | 0.7134 | 0.7301 | 0.7726 | 0.7724 |
| hist. GBDT | 0.6966 | 0.6936 | 0.8393 | 0.8392 |
| 1-D CNN | 0.7289 | 0.7354 | 0.8321 | 0.8336 |

协议 B（随机 cycle 划分）的测试 run 100% 出现在训练集里，macro-F1 因此被抬高 **+0.06～+0.14**。
**要用官方 run 级协议（A）报告指标**；完整分析见 [`docs/research/03-arc-welding-check.md`](../../docs/research/03-arc-welding-check.md)。

## 小参数量深度网络对照（test，阈值 0.5）

| 模型 | 参数量 | A macro-F1 | A PR-AUC | 5 折 run CV F1 |
| --- | ---: | ---: | ---: | ---: |
| 1-D CNN（基线） | 102,114 | 0.7289 | 0.7803 | 0.6635 ± 0.0538 |
| TCN | 99,650 | 0.7295 ± 0.0066 | 0.7383 | 0.6936 ± 0.0765 |
| tiny Transformer | 70,978 | 0.7301 ± 0.0101 | 0.7769 | 0.6764 ± 0.0902 |
| ResNet-1D | 79,618 | 0.7467 ± 0.0069 | 0.7799 | 0.6823 ± 0.0699 |

三个 7–10 万参数模型在官方划分上与 CNN 同档，CV 上 TCN 略高但差距在折间噪声内（±0.05–0.09）；
官方 8 run 划分比 CV 高 +0.04～+0.07。**深模型没有推翻 HGB 的 PR-AUC 优势（0.832）**，
说明 403 维统计特征的信息已被树模型吃满。完整分析见
[`docs/research/04-arc-welding-deep.md`](../../docs/research/04-arc-welding-deep.md)。

## 环境与沙箱注意

- Python 3.11.16（`../.venv`，即仓库根 `.venv`）：pandas 3.1.2、scikit-learn 1.9.1、torch 2.11.0+cu128（RTX 5070 Laptop 8 GB）。
- `src/deep.py` 不需要 `OMP_NUM_THREADS=1`（无 joblib 并行），但保持与基线一致的环境变量便于比较。
- 本机 DSH 文件沙箱禁止命名管道，`joblib` 的 threading 后端会 `PermissionError: [WinError 5]`；
  **必须**设 `OMP_NUM_THREADS=1`（sklearn 走顺序后端，结果不变、只是慢）。`py-spy` 亦不可用。
- `scripts/download-datasets.ps1` 在这台机器上下载 zenodo 会因 `curl`/schannel `SEC_E_NO_CREDENTIALS`
  失败，故本目录用纯 Python Range 下载。
- CNN 固定 cuDNN deterministic 模式；此前非确定模式下重复跑有 ~0.015 macro-F1 的漂移（见 `results/baseline.json` 的 `rerun_note`）。
