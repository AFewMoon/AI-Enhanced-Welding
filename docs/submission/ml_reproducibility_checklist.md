# ML Reproducibility Checklist（DMLR / NeurIPS 风格草稿）

> 填表人：主 Agent 草稿，2026-12-27。状态列：✅ 已满足 / 🟡 发布前需补 / ⬜ 写稿阶段补；当前清单项全部 ✅；Round 2/3 修正后 GitHub `main` 内容提交 `2fc54a2`（后续仅补投稿元数据），早期 Release `v1.0.0` 与 Zenodo DOI `10.5281/zenodo.25683211` 为较早快照，不含 Round 2/3 修正；DMLR 已于 2026-12-27 19:00 CST 提交（OpenReview Paper #371，https://openreview.net/forum?id=SZsX2Ftqvr），并于 Round 2（约 21:50 CST）、Round 3（约 22:35 CST）提交 Revision；arXiv 待注册（`afewmoon@163.com` 未注册；2026-12-27 22:35 CST 复查注册页仍为 410 至 Dec 28）后提交。
> 对应证据文件（数字逐项可追）：`experiments/*/results/*.json|csv`、`docs/datacards/*.md`、`docs/reproducibility.md`、`requirements-lock.txt`。

## 1. General

| 项 | 状态 | 说明 / 证据 |
|---|---|---|
| 论文包含理论结果并给出证明？ | NA | 纯实证/测量学研究 |
| 代码、数据、补充材料可访问，且含复现全部结果的脚本与文档？ | ✅ | 代码/结果/数据卡已以 GPL-3.0-only 发布于 https://github.com/AFewMoon/AI-Enhanced-Welding （修复后的证据包以 `main` 内容提交 `2fc54a2` 为准；早期 Release `v1.0.0`）；Zenodo v1.0.0 较早快照 DOI https://doi.org/10.5281/zenodo.25683211 （概念 DOI https://doi.org/10.5281/zenodo.25683210）不含 Round 2/3 修正，未创建新版本/新 DOI；`docs/reproducibility.md` 逐实验给命令；不重分发原始数据（仅哈希/划分 ID） |
| 说明复现全部结果所需的总计算量与时间？ | ✅ | `docs/reproducibility.md` §5 与论文 Appendix D：E3 约 20+ GPU·h；E4 特征 148 s + 探针 5 min；E5 约 50 min；E1 3 min |
| 给出复现的许可证？ | ✅ | 代码/结果/文档：GPL-3.0-only（仓库根 `LICENSE`）；数据依原许可，见 `DATA_LICENSE.md` 与 `docs/datacards/README.md` |
| 提交次优结果/失败案例？ | ✅ | weld-surface 单划分如实列 audit-only；RIAWELC dHash 人工盲评失败（76% "?"）如实写 limitation；MAW 官方 A 偏乐观如实报 |

## 2. Data

| 项 | 状态 | 说明 / 证据 |
|---|---|---|
| 说明数据收集/筛选流程及训练/验证/测试划分？ | ✅ | `docs/datacards/{hf-od,riawelc,maw,weld-surface}.md`；`docs/datasets/01,04` |
| 数据集规模、来源、许可、获取 URL？ | ✅ | 同上；许可表见 `docs/datacards/README.md` |
| 公开新数据集或说明获取方式？ | ✅ | 不发布新数据；RIAWELC 只发划分 ID/哈希（无 LICENSE，不再分发图像）；GDXray 未纳入 |
| 给出数据预处理代码与原始数据？ | ✅ | `experiments/leakbench/src/{adapters,core}.py`、`experiments/detbench/src/prepare_data.py`；原始数据 URL 见数据卡 |
| 数据划分有泄漏风险的控制？ | ✅ | 本文核心贡献：E1 审计（sha256/dHash/家族/run）+ 组级干净划分 + `split_audit.json` 回归断言 |
| 人工标注/众包细节与标注者一致性？ | ✅ | E2 为单标注者盲评（作者本人，200 HF + 200 RIAWELC 对，5 个 dHash 距离层）；无标注者间一致性，已在论文 §4/§7 明确列为 limitation |

## 3. Model

| 项 | 状态 | 说明 / 证据 |
|---|---|---|
| 清晰描述模型与算法？ | ✅ | YOLO11n/s、YOLOv8n/s（ultralytics 8.4.231）；ResNet-18 ImageNet1K 冻结特征 + LogisticRegression(C=1, balanced)；logreg/HGB/1D-CNN/TCN/Transformer/ResNet1D |
| 给出模型选择/超参搜索流程与范围？ | ✅ | 沿用既有配置（`experiments/*/src/*.py` 默认超参）；E3 未做按协议超参搜索（固定 30 epoch、640、batch 8/16）；§5.1、§7.3 与 Appendix D 均已说明"固定默认配置，不做按协议调参，避免泄漏协议间调参不对称" |
| 给出模型复杂度/算力/推理时间？ | ✅ | 硬件与总计算量见 `docs/reproducibility.md` §1/§5 与论文 Appendix D；参数量表已补入论文 Appendix D（"Model complexity" / "模型复杂度"）：YOLO11n 2.6M、YOLOv8n 3.2M、YOLO11s 9.4M、YOLOv8s 11.2M、ResNet-18 约 11.7M |
| 报告超参数来源代码位置？ | ✅ | 各 `src/*.py`；命令见 `docs/reproducibility.md` §4 |

## 4. Experiments

| 项 | 状态 | 说明 / 证据 |
|---|---|---|
| 明确随机种子、计算环境、硬件？ | ✅ | `docs/reproducibility.md` §1/§3（种子表 + 硬件）+ `requirements-lock.txt` |
| 报告均值±标准差或置信区间（多次运行）？ | ✅ | E3 5 seeds + 组 bootstrap；E4 3 split seeds + 400 次簇 bootstrap；E5 5 折 ×5 替代划分；E1 计数精确值 |
| 说明统计显著性检验？ | ✅ | 论文按效应量 + 区间报告：E3 20/20 seed 配对 Δ 均 >0、E4 底片簇 bootstrap 95% CI（400 次）、E5 5 折/5 次替代划分 mean±sd；E6 只报告 Spearman ρ 及渐近 p（t 近似，未按数据集内非独立性校正），并声明其为描述性关联，不作因果显著性主张 |
| 给出所有基线在同一协议下的对照？ | ✅ | E5 同折同种子全模型矩阵（`protocol_matrix.json`）；E4 official vs radiograph vs plate；E3 official vs families vs random_item |
| 说明计算基础设施/云服务？ | ✅ | 单卡 RTX 5070 Laptop 8GB（`docs/reproducibility.md`） |
| 提供实验代码与结果文件？ | ✅ | `experiments/*/results/*`、`deep.csv`、`protocol_matrix.json`、`probe.json`、`dose_response.json` |

## 5. 待办汇总（投稿前清）

1. ~~GitHub release tag `v1.0.0` + Zenodo DOI，并把 DOI 写回 README/论文。~~ 早期归档已完成（2026-12-27）：GitHub Release `v1.0.0`（tag 指向 `c5975fb`）；Zenodo DOI `10.5281/zenodo.25683211`（概念 DOI `10.5281/zenodo.25683210`）。Round 2/3 后复查：Zenodo 未登录且无 API token，未创建 v1.0.1/新 DOI；论文、README、CITATION 与投稿文档已改为说明修复后的证据包以 GitHub `main` 内容提交 `2fc54a2`（或之后）为准，Zenodo v1.0.0 为较早快照且不含 Round 2/3 修正。
2. 作者信息已定稿为独立研究者 Zeng Zirui（公开邮箱 AFewMoon@163.com；ORCID `0009-0000-8803-9345`；OpenReview `Zeng_Zirui1`）；COI、无外部资助、无竞争利益及与数据集作者无合作关系已于 2026-12-27 由作者确认（见 `coi.md` 与 `paper/submission_todo.md`）。
3. 论文正文已补超参与算力/模型参数量说明（§5、Appendix D）；独立数据卡 PDF 已生成（`paper/data_cards_en.pdf`，源 `paper/data_cards_en.tex`）。