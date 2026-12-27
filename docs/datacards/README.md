# Datasheets / Data Cards — 焊接与无损检测数据集（DMLR 投稿用）

> 按 DMLR 数据集类稿件要求整理（Gebru et al. Datasheets for Datasets 结构 + 审计结果 + 推荐划分 + 许可/再分发限制）。
> 审计数字来源：`experiments/leakbench/results/{cross_audit.json, */audit.json, leak_cards/*.md}`；重跑 `experiments/leakbench/src/run_all.py`。

| 卡片 | 数据集 | 任务 / 模态 | 规模 | 许可 | 在论文中角色 |
|---|---|---|---|---|---|
| [hf-od.md](hf-od.md) | HF welding-defect-od | 目标检测 / 图像 | 2,028 图（1,619/283/126） | CC0-1.0 | 主线：E1/E2/E3 |
| [riawelc.md](riawelc.md) | RIAWELC | 4 分类 / X 射线 | 24,407 图（15,863/6,101/2,443） | 作者声明 freely released，仓库**无 LICENSE** | 主线：E1/E2/E4 |
| [maw.md](maw.md) | Metal Arc Welding (MAW) | 过程质量 / 时序表格 | 209,185 cycle × 403 列；68 run；3 experiment | CC-BY-4.0 | 主线：E1/E5 |
| [weld-surface.md](weld-surface.md) | Weld Surface Defect Detection (Zenodo) | 目标检测 / 图像 | zip 内 90 张 test 图 | CC-BY-4.0 | audit-only（单划分） |

## 通用红线

- **RIAWELC 不随论文/仓库再分发图像**：仓库只放 `file_hashes.json`（每张图的 sha256/dHash/家族 ID）与推荐划分 ID 清单；读者自行从原作者仓库下载（`https://github.com/stefyste/RIAWELC`，19 个 RAR 分卷）。
- **GDXray**（未纳入主表）：许可禁止再分发、须引 JNDE 2015；本次未下载。
- HF-OD（CC0）与 MAW / weld-surface（CC-BY-4.0）可在署名/保持许可的前提下再分发；MAW 需引 Zenodo DOI `10.5281/zenodo.7023253`（v2 记录 `10017718`）。
- 论文中的图**不放受限图像**；RIAWELC 只用哈希/统计量/（若需要）经许可的缩略示例或由读者本地重绘。

## 复现入口

| 内容 | 位置 |
|---|---|
| 审计工具 | `experiments/leakbench/src/{core,adapters,maw,run_all,make_cards,make_fig_matrix}.py` |
| 审计结果 | `experiments/leakbench/results/`（`cross_audit.json`、`*/audit.json`、`leak_cards/`、`fig10_leakage_matrix.png`） |
| 盲评（E2） | `experiments/leakbench/annotation/`、`results/{annotation_validity.json, E2_SUMMARY.md}` |
| HF 检测基准（E3） | `experiments/detbench/`（`deep.csv`、`analyze_seeds.py`） |
| RIAWELC 分类基准（E4） | `experiments/clsbench/`（`features.py`, `probe.py`, `results/probe.json`） |
| MAW 基准（E5） | `experiments/arcweld/`（`protocol_matrix.py`, `deep_repeats.py`, `protocol_matrix_summary.py`, `results/protocol_matrix.json`） |
| 研究笔记 | `docs/research/06-leakage-audit.md` |