# Data Card — Metal Arc Welding（MAW / Predictive Quality Arc Welding Dataset）

## 1. 基本信息

| 项 | 内容 |
|---|---|
| 任务 / 模态 | 电弧焊过程质量二分类（good / bad），电流-电压周期信号 + 工艺元数据（表格/时序） |
| 规模 | 209,185 个焊接 cycle × 403 列（400 步 × 2 通道电流/电压 + 元数据）；**68 个 welding run、3 个 experiment**；有标签 96,408（bad 49,742 / good 46,666），未标注 112,777（-1，占 53.9%） |
| 来源 | Zenodo v2 记录 https://zenodo.org/records/10017718 （最新 15497262；concept DOI `10.5281/zenodo.7023253`），University of Wuppertal |
| 本地落盘 | `data/raw/metal-arc-welding/processed_asimow_dataset.csv`（1.32 GB，MD5 `8245bfaa33d432341a2a9e7d4b4082b5` 已核验） |
| 许可 | **CC-BY-4.0**（须署名 + 引用） |
| 采集 | 电流/电压同步 100 kHz 采样（最大允许误差 0.5%）；标签由焊接质量判定得到 |

## 2. 官方划分（protocol A）

- 官方按 **welding run** 划分：train 52 run、valid 8 run、test 8 run（eval 11,062 cycles / 8 runs）。
- 审计（`experiments/leakbench/results/maw/audit.json`）：test/valid 测试 cycle 的 run 命中 train run 的比例均为 **0.0%**（run 重叠 0）；**官方划分无 run 级泄漏**。
- 三个 experiment 在官方各划分中均有出现（experiment 不是划分单位）——同一 experiment 内跨 run 的工艺/材料相似性是待检验的泛化难点。

## 3. 泄漏审计对照

| 划分协议 | run 重叠（train∩test） | 测试 cycle 的 run 在 train 中 | 说明 |
|---|---:|---:|---|
| 官方 run 级划分（A） | 0 | 0.0% | 干净 |
| 随机 **cycle** 80/10/10（B，seed 0） | 68/68 | **100.0%** | 同 run 的 cycle 同时进 train/test |
| 随机 cycle 10 seeds | 68 | 均值 100%（范围 100–100%） | 并非偶然 |

## 4. 基准协议矩阵（E5；`experiments/arcweld/results/protocol_matrix.json`、`fig8_protocol_forest.png`）

- **A 官方 run 级划分（一次划分，52/8/8；深度模型取 5-seed 均值，LogReg/HistGBDT 单次拟合）** test macro-F1：LogReg 0.713、HistGBDT 0.697、CNN-1D 0.729、TCN 0.729、Transformer 0.730、ResNet-1D 0.747。
- **5 折 run-level CV（同折同种子）**：LogReg 0.743±0.044、HistGBDT 0.683±0.081、CNN-1D 0.663±0.060、TCN 0.694±0.086、Transformer 0.676±0.101、ResNet-1D 0.682±0.078。
- **5 次替代 run 级划分（seed 100–104，8/8 run、run 泄漏 0、1 seed/划分）**：
  - LogReg 0.694±0.135（0.553–0.918）、HistGBDT 0.610±0.170（0.410–0.859）；
  - CNN-1D 0.601±0.164、TCN 0.600±0.163、Transformer 0.614±0.175、ResNet-1D 0.598±0.161（4 模型 × 5 划分 = 20 个结果，全网格 0.398–0.872）。
- **B 随机 cycle 划分（100% run 泄漏）**：LogReg 0.773、HistGBDT 0.839、CNN-1D 0.832、TCN 0.841、Transformer 0.834、ResNet-1D 0.858。
- **排序翻转**：A vs 替代 run 划分 Kendall τ = −0.467（15 对中 11 对翻转）；A vs run CV5 τ = −0.20（9/15）；A vs 随机 cycle τ = +0.467（4/15 翻转）；随机 cycle vs 替代 run 划分 τ = −0.733（13/15 翻转）。
- **结论**：5 次替代 run 划分的样本 SD 为 0.135–0.175 macro-F1（不亚于“泄漏虚高”），因此单次官方 run 划分也可能有同量级偏差；报告 MAW 结果应给 5 次替代 run 划分或 5 折 CV 的均值±sd，而不是单次 A 的数字。

## 5. 已知问题 / 建议

- 未标注（-1）占 53.9%，训练/评估只用有标签 cycle；不要把它当负类。
- run 级（而非 cycle 级）是唯一有物理意义的划分单位；**随机 cycle 划分禁止作为选型依据**。
- 68 run / 3 experiment 规模小，任何单次 run 划分的方差都很大；建议始终报告多种子 × 多划分。
- 许可 CC-BY-4.0：再分发须保留署名与许可，引用 Zenodo DOI `10.5281/zenodo.7023253`。