# 06 — 跨数据集划分泄漏审计（E1）、反事实基准（E3–E5）与剂量-反应（E6）

> 数据来源：`experiments/leakbench/results/{cross_audit.json, hf-od/audit.json, riawelc/audit.json, maw/audit.json, weld-surface/audit.json, dose_response.json}`；
> 图：`experiments/leakbench/results/fig10_leakage_matrix.png`、`fig9_dose_response.png`；E4：`experiments/clsbench/results/{probe.json, E4_SUMMARY.md}`；E5：`experiments/arcweld/results/protocol_matrix.json`、`fig8_protocol_forest.png`；E7：`docs/datacards/*`、`docs/reproducibility.md`、`requirements-lock.txt`。
> 全部数字可由 `experiments/leakbench/src/run_all.py`、`experiments/clsbench/src/{features.py, probe.py}`、`experiments/arcweld/src/{protocol_matrix.py, deep_repeats.py, protocol_matrix_summary.py}`、`experiments/leakbench/src/make_dose_response.py` 重跑。

## 1. E1 统一口径审计（4 个数据集、3 种模态）

口径（全部在 `leakbench/src/core.py`）：sha256 精确重复；dHash 8×8 汉明距离阈值网格 ≤4/6/8/10/12（并查集连通组 + 到 train 的最近邻占比）；来源家族解析；按"最大非 train 划分"汇总。

| 数据集 | 任务 / 模态 | 规模 | 精确重复（与 train 字节相同） | dHash≤8 最近邻 train | 主家族·图级泄漏 | 备注 |
|---|---|---|---:|---:|---:|---|
| **HF-OD** (`hf-welding-defect-od`) | 检测 / 图像 | 2,028 图（train 1,619 / valid 283 / test 126） | valid 0.71% / test 0.79% | valid 53.7% / test 57.1% | family_fine：valid 38.9% / test 45.2% | 回归复现 e1：family_coarse 组泄漏 valid 60.4% / test 57.6%，图级 81.6% / 78.6%；推荐分组 684 组、最大组 125 张 |
| **RIAWELC** | 4 分类 / X 射线 | 24,407 图（15,863 / 6,101 / 2,443） | valid 0% / **test 100%（2,443/2,443）** | valid 37.8% / **test 100%** | radiograph（底片曝光）：valid 100% / test 100% | 全库仅 **109** 张底片曝光（29 块试板）；train–valid 共享 107、train–test 共享 108 个底片；**test 的 2,443 张 PNG 与 train 中同名同类图字节完全相同** |
| **MAW** (`metal-arc-welding`) | 过程质量 / 时序表格 | 209,185 cycle、68 run、3 experiment | — | — | 官方 run 划分：**0%**（test 8 run 全未见） | 协议 B（随机 cycle 80/10/10）seed 0：**100%** 测试 cycle 的 run 出现在 train，run 重叠 68/68；10 seeds 均值 100% |
| **weld-surface** | 检测 / 图像 | 90 张（仅 test 单划分） | — | — | —（单划分，无跨划分泄漏可算） | 53 个 family_fine 组（最大 5 张），exact 0，dHash≤8 无跨组近邻；仅作 audit-only |

关键结论：

1. **HF-OD**：家族结构在三种口径下都泄漏（family_fine/coarse、近重复、少量精确重复），家族泄漏随阈值单调；推荐分组（family_fine ∪ sha256 ∪ dHash≤8）684 组、179 组跨官方划分。
2. **RIAWELC（本次新发现，最严重）**：官方 `testing` 的 2,443 张图 **100% 是 `training` 中同名同类文件的精确拷贝**（独立复核确认，如 `bam5_Img2_A80_S5_[3][10].png` 在 train 与 test 字节相同）；同时整个数据集只有 109 张源底片、29 块试板，官方随机 65/25/10 划分使同一底片的不同裁剪窗口同时落入 train/valid/test（底片级图泄漏 100%）。`validation` 无精确重复但底片级仍 100% 泄漏、dHash≤8 近邻 37.8%。→ **在官方 test 上报的任何 RIAWELC 精度基本是背诵训练集的结果**。
3. **MAW**：官方 run 级划分确实干净（0 泄漏，回归一致）；默认"随机按 cycle 分"则有 100% run 级泄漏，泄漏量级取决于划分协议而非数据本身。
4. **weld-surface**：只发布 test 划分，无法做跨划分审计，如实列为 audit-only（预注册"没泄漏也照报"）。

## 2. E4 — RIAWELC 分类反事实（ResNet-18 冻结特征 + 线性探针）

设置：全库 24,407 张经冻结 ImageNet-1K ResNet-18 前向（224×224，RGB）得 512 维嵌入；`LogisticRegression(class_weight='balanced', C=1)`，标准化仅用训练折。干净协议：**radiograph-grouped 5 折**（同一底片曝光家族绝不同时进 train/test，按图数贪心均衡，5 折约 4,880 张/折，组重叠 0）；更严的 **plate-grouped 5 折**（同试板也不可见）。**3 个划分种子 [0,1,2] × 5 折**；bootstrap 95% CI 按底片簇重采样（400 次，seed 0）。

| 协议 | Acc | Macro-F1 | BalAcc | PR-AUC | 各类召回 CR / LP / ND / PO |
|---|---:|---:|---:|---:|---|
| official → test | **98.4** | 98.4 | 98.6 | 99.8 | 97.1 / 98.9 / 99.8 / 98.4 |
| official → valid | 95.3 | 95.2 | 95.4 | 98.6 | 94.0 / 93.9 / 99.0 / 94.6 |
| radiograph-grouped 5 折（3 seed 均值 pooled OOF） | 89.1±0.1 | 88.5±0.1 | 88.7±0.1 | 93.0±0.1 | 87.1 / 80.0 / 95.1 / 92.8（seed0） |
| plate-grouped 5 折（3 seed 均值 pooled OOF） | 79.6±0.0 | 79.0±0.0 | 79.7±0.0 | 78.7±0.0 | 66.2 / 68.4 / 95.6 / 88.5（seed0） |

- Δ（official − radiograph-grouped，3 seed 均值）：Acc **+9.3 pp**，Macro-F1 **+9.85 pp**，PR-AUC **+6.8 pp**；Δ（official − plate-grouped）：Acc **+18.8 pp** / Macro-F1 **+19.4 pp** / PR-AUC **+21.1 pp**。
- 底片簇 bootstrap 95% CI：official test Acc [97.75, 99.02]%、Macro-F1 [97.62, 98.95]%、PR-AUC [99.57, 99.90]%；radiograph-grouped（seed0）Acc [86.92, 91.27]%、Macro-F1 [86.17, 90.43]%、PR-AUC [90.36, 94.88]%；plate-grouped（seed0）Acc [72.86, 85.36]%。
- 划分种子稳健性：radiograph 3 seed pooled OOF 的 sd ≤0.14 pp（accuracy 0.13、macro-F1 0.12、balanced accuracy 0.09、PR-AUC 0.14）；plate 3 seed pooled OOF 完全一致（sd=0.0，确定性 lbfgs + 全库每图恰被预测一次的 pooled 口径对折分配不敏感）。
- 逐类看：ND 几乎不受影响（99.8→95.1→95.6），**CR（裂纹）从 97.1% 掉到 66.2%、LP 从 98.9% 掉到 68.4%** —— 泄漏掩盖的正是稀有/难类。
- 解释：official→test 的 98.4% 主要反映"训练集里有完全相同的 2,443 张图"；official→valid（同底片不同裁剪、无精确重复）已降到 95.3%；去掉底片家族共享再降 9.3 pp；去掉试板共享再降 18.8 pp。
- 未做：端到端微调交叉验证（按计划放 appendix/下一版，当前探针结论只依赖冻结特征）。

## 3. E5 — MAW 协议矩阵（`protocol_matrix.json` / `fig8_protocol_forest.png`）

macro-F1（均值±sd；A 官方为 deep 模型 5 seed 均值 / logreg、HGB 单次拟合；run_cv5 每折 1 seed；repeated_run5 为 5 次替代 run 级划分 seed 100–104，8/8 run 划分、run 泄漏 0）：

| 模型 | A official | run_cv5（5 折） | repeated_run5（5 次独立划分） | B random_cycle（泄漏 100%） |
|---|---:|---:|---:|---:|
| logreg | 0.713 | 0.743±0.044 | 0.694±0.135 | 0.773 |
| hist_gbdt | 0.697 | 0.683±0.081 | 0.610±0.170 | 0.839 |
| cnn_1d | 0.729 | 0.663±0.060 | 0.601±0.164 | 0.832 |
| tcn | 0.729 | 0.694±0.086 | 0.600±0.163 | 0.841 |
| transformer | 0.730 | 0.676±0.101 | 0.614±0.175 | 0.834 |
| resnet1d | 0.747 | 0.682±0.078 | 0.598±0.161 | 0.858 |

- **单一划分的抽样方差主导**：同一模型跨 5 次合法 run 划分的 sd 高达 0.135–0.175（logreg 0.553–0.918、HGB 0.410–0.859），远大于通常报告的"泄漏虚高"；官方 A 的排名（resnet1d > transformer > tcn > cnn_1d > logreg > HGB）与重复 run 划分（logreg > transformer > HGB > cnn_1d > tcn > resnet1d）几乎反转：**Kendall τ = −0.467，15 对中 11 对翻转**；A vs run_cv5 τ = −0.2（9/15 翻转）；A vs B τ = +0.467（4/15 翻转）；B vs 重复 run 划分 τ = −0.733（13/15 翻转）。
- **泄漏效应（B vs clean）**：6 个模型 macro-F1 提高 +7.9 至 +26.0 pp（相对 +11.4% 至 +43.4%）：logreg 0.773 vs 0.694（+11.4%）、HGB 0.839 vs 0.610（+37.6%）、CNN 0.832 vs 0.601（+38.4%）、TCN 0.841 vs 0.600（+40.1%）、Transformer 0.834 vs 0.614（+35.8%）、ResNet-1D 0.858 vs 0.598（+43.4%）；A 本身比 repeated clean 均值高 0.020–0.149 macro-F1，说明官方单划分也偏乐观。
- **E5 已完成（2026-12-27）**：深度模型协议 B 已补齐（`deep_repeats.py --part protocol_b --b-seeds 0`），`protocol_matrix_summary.py` 已重生成 `protocol_matrix.json` 与 `fig8_protocol_forest.png`；论文 Table 7 / Fig. 5 即基于此版本。

## 4. E6 — 暴露量与分数虚高（最终 12 点版）

`dose_response.json` / `fig9_dose_response.png`（新图在论文中为 `paper/figures/fig6_exposure_inflation.png`）：横轴=泄漏暴露量（测试集中与训练同主家族的样本占比；HF-OD 0.4524，RIAWELC 与 MAW 随机 cycle 为 1.0），纵轴=原始相对虚高 Δ% 与天花板校正的 headroom recovery = (leaky−clean)/(100−clean)（由未舍入分数计算）。最终 n=12 个点（Δ% / headroom）：HF-OD YOLO11n 80.2/14.6、YOLOv8n 68.7/15.5、YOLO11s 97.4/17.2、YOLOv8s 145.7/24.6；RIAWELC acc/F1 +10.4/85.6、+11.1/85.9；MAW LogReg/HistGBDT/CNN-1D/TCN/Transformer/ResNet-1D +11.4/25.7、+37.6/58.8、+38.4/57.9、+40.1/60.2、+35.8/56.9、+43.4/64.6。Spearman：headroom ρ=0.819（p≈0.0011），raw Δ% ρ=−0.819（同样 p，天花板效应）；但注意暴露量只有两个取值且同数据集点不独立，**这是两水平之间的排序关联而非剂量-反应斜率**；同一暴露量 1.0 下 headroom 从 25.7% 到 85.9% 不等，说明暴露量不能单独决定虚高幅度。论文按“量级与异质性 + 描述性 rank association”写，对协议切换实际效果的干预证据依赖 §5 的协议干预，并不单独识别泄漏的因果效应。

## 5. 当前状态（2026-12-27）

- E1–E6 全部完成；E7 发布包已以 GPL-3.0-only 推送至 https://github.com/AFewMoon/AI-Enhanced-Welding （main 分支，作者署名 Zeng Zirui）；数据卡/投稿材料已按 sample SD 与最终数字同步（含 2026-12-27 第二轮与第三轮勘误；详细修正记录见 `paper/paper_self_review_round3.md` 与 `paper/submission_todo.md`）。
- 论文：`paper/main.pdf`（英文，29 页，DMLR preprint 模板，正文 pp. 1–21 + 参考文献 pp. 22–24 + 附录 A–D pp. 25–29；中文翻译版 25 页），源文件 `paper/main.tex`、`paper/main_zh.tex`、`paper/references.bib`、`paper/figures/`；未决项见 `paper/submission_todo.md`。
- 当前状态（2026-12-27）：DMLR 投稿已于 2026-12-27 19:00 CST 提交（OpenReview Paper #371，https://openreview.net/forum?id=SZsX2Ftqvr）；GitHub `v1.0.0` Release 与 Zenodo DOI `10.5281/zenodo.25683211` 已发布；arXiv 待注册（`afewmoon@163.com` 未注册，注册页临时 410 至 Dec 28）后提交；可选加强（E4 端到端微调、E2 第二标注者、合成 dose–response 沙盘）尚未做。