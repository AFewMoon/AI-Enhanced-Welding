# ML Reproducibility Checklist（DMLR / NeurIPS 风格草稿）

> 填表人：主 Agent 草稿，2026-12-27。状态列：✅ 已满足 / 🟡 发布前需补 / ⬜ 写稿阶段补。
> 对应证据文件（数字逐项可追）：`experiments/*/results/*.json|csv`、`docs/datacards/*.md`、`docs/reproducibility.md`、`requirements-lock.txt`。

## 1. General

| 项 | 状态 | 说明 / 证据 |
|---|---|---|
| 论文包含理论结果并给出证明？ | NA | 纯实证/测量学研究 |
| 代码、数据、补充材料可访问，且含复现全部结果的脚本与文档？ | 🟡 | 代码与结果在本地仓库；发布 GitHub + Zenodo DOI 后 ✅；`docs/reproducibility.md` 逐实验给命令 |
| 说明复现全部结果所需的总计算量与时间？ | ✅ | `docs/reproducibility.md` §5：E3 约 20+ GPU·h；E4 特征 148 s + 探针 5 min；E5 约 50 min；E1 3 min |
| 给出复现的许可证？ | 🟡 | 代码计划 MIT/Apache-2.0（待定）；数据依原许可，见 `docs/datacards/README.md` |
| 提交次优结果/失败案例？ | ✅ | weld-surface 单划分如实列 audit-only；RIAWELC dHash 人工盲评失败（76% "?"）如实写 limitation；MAW 官方 A 偏乐观如实报 |

## 2. Data

| 项 | 状态 | 说明 / 证据 |
|---|---|---|
| 说明数据收集/筛选流程及训练/验证/测试划分？ | ✅ | `docs/datacards/{hf-od,riawelc,maw,weld-surface}.md`；`docs/datasets/01,04` |
| 数据集规模、来源、许可、获取 URL？ | ✅ | 同上；许可表见 `docs/datacards/README.md` |
| 公开新数据集或说明获取方式？ | ✅ | 不发布新数据；RIAWELC 只发划分 ID/哈希（无 LICENSE，不再分发图像）；GDXray 未纳入 |
| 给出数据预处理代码与原始数据？ | ✅ | `experiments/leakbench/src/{adapters,core}.py`、`experiments/detbench/src/prepare_data.py`；原始数据 URL 见数据卡 |
| 数据划分有泄漏风险的控制？ | ✅ | 本文核心贡献：E1 审计（sha256/dHash/家族/run）+ 组级干净划分 + `split_audit.json` 回归断言 |
| 人工标注/众包细节与标注者一致性？ | 🟡 | E2 为单标注者盲评（作者本人），未见标注者间一致性；写 limitation（`experiments/leakbench/results/E2_SUMMARY.md`） |

## 3. Model

| 项 | 状态 | 说明 / 证据 |
|---|---|---|
| 清晰描述模型与算法？ | ✅ | YOLO11n/s、YOLOv8n/s（ultralytics 8.4.231）；ResNet-18 ImageNet1K 冻结特征 + LogisticRegression(C=1, balanced)；logreg/HGB/1D-CNN/TCN/Transformer/ResNet1D |
| 给出模型选择/超参搜索流程与范围？ | 🟡 | 沿用既有配置（`experiments/*/src/*.py` 默认超参）；E3 未做超参搜索（固定 30 epoch, 640, batch 8/16）→ 正文写"固定默认配置，不做调参，避免泄漏协议间调参不对称" |
| 给出模型复杂度/算力/推理时间？ | 🟡 | 硬件表在 `docs/reproducibility.md` §1/§5；写稿时补参数量表（YOLO11n 2.6M / 11s 9.4M；ResNet-18 11.7M） |
| 报告超参数来源代码位置？ | ✅ | 各 `src/*.py`；命令见 `docs/reproducibility.md` §4 |

## 4. Experiments

| 项 | 状态 | 说明 / 证据 |
|---|---|---|
| 明确随机种子、计算环境、硬件？ | ✅ | `docs/reproducibility.md` §1/§3（种子表 + 硬件）+ `requirements-lock.txt` |
| 报告均值±标准差或置信区间（多次运行）？ | ✅ | E3 5 seeds + 组 bootstrap；E4 3 split seeds + 400 次簇 bootstrap；E5 5 折 ×5 替代划分；E1 计数精确值 |
| 说明统计显著性检验？ | 🟡 | 计划在 E3/E4/E5 给出配对 Δ 的 bootstrap CI（`analyze_seeds.py`、`probe.json`）；不作 p 值主张，按效应量与区间报告 |
| 给出所有基线在同一协议下的对照？ | ✅ | E5 同折同种子全模型矩阵（`protocol_matrix.json`）；E4 official vs radiograph vs plate；E3 official vs families vs random_item |
| 说明计算基础设施/云服务？ | ✅ | 单卡 RTX 5070 Laptop 8GB（`docs/reproducibility.md`） |
| 提供实验代码与结果文件？ | ✅ | `experiments/*/results/*`、`deep.csv`、`protocol_matrix.json`、`probe.json`、`dose_response.json` |

## 5. 待办汇总（发布前必须清）

1. GitHub 仓库初始化 + 清理大文件（`data/` 不进 git；`.gitignore`）；MIT/Apache-2.0 许可文件 + 数据许可对照；Zenodo DOI。
2. `run_all --smoke`：3–5 分钟从已有结果/小样本重出主表与主图的冒烟脚本（W4 做）。
3. 作者信息、COI、致谢（见 `coi.md` 占位）。
4. 写稿阶段在正文§5 报告参数量/推理时间表。