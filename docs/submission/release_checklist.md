# 发布清单：GitHub + Zenodo + OpenReview（E7 / 写稿前门禁）

## 1. 可以发布的（许可允许）

| 内容 | 位置 | 许可/说明 |
|---|---|---|
| 全部代码（leakbench / detbench / arcweld / clsbench / weldbench） | `experiments/*/src/`、`experiments/*/README.md` | 新建仓库 LICENSE（建议 MIT 或 Apache-2.0，❓待用户定） |
| 审计结果、汇总 JSON/CSV、图 | `experiments/*/results/`（不含权重、predictions/runs 大量中间件） | 随代码许可 |
| 数据卡 | `docs/datacards/*.md`（可导 PDF 作为 DMLR 数据集文档） | CC-BY-4.0 |
| 复现文档、锁版本 | `docs/reproducibility.md`、`requirements-lock.txt` | 随代码许可 |
| 划分清单/哈希 | HF-OD（CC0）：可发推荐划分 ID 列表；RIAWELC：**只发文件 sha256/dHash 与划分 ID**（不发图）；MAW（CC-BY-4.0）：发 run 划分表并署名；weld-surface：发审计卡 | 见 `docs/datacards/README.md` 许可对照 |
| 论文源文件/图表脚本 | `paper/`（待建） | 随代码许可 |

## 2. 禁止发布 / 不纳入 git 的

- `data/`（所有原始与处理数据，1.3 GB+）；`.venv/`；`experiments/*/models/*.pth`、`*.pt`（权重可下载重建）；`experiments/detbench/runs/`、`predictions/` 等中间产物；`.tmp/`。
- RIAWELC 任何原始图像或缩略图（无 LICENSE；`experiments/leakbench/annotation/pairs/` 下的缩略图也**不发布**，盲评页仅本地用）。
- GDXray 任何图像（未下载、未分发）。
- 个人路径/账号信息（`.tmp/*.log` 中的本机路径）。

## 3. Zenodo 归档步骤（待做）

1. 仓库根 `LICENSE`（代码）+ `DATA_LICENSE.md`（数据许可对照表，摘自 `docs/datacards/README.md`）+ 确认 `.gitignore` 覆盖上节。
2. GitHub 建公开仓库（❓ 用户名/组织待定）→ push → GitHub Release v1.0。
3. Zenodo 关联 GitHub repo → 触发归档 → 得 DOI；把 DOI 写进 `README.md`、数据卡、论文 Data/Code Availability。
4. 在干净目录按 `docs/reproducibility.md` §4 重跑主表/主图（或 `run_all --smoke`）留证据。

## 4. DMLR / OpenReview 提交包（2027-02-05 前）

- [ ] 正文 PDF（DMLR LaTeX 模板，无页数上限，single-blind）
- [ ] 数据卡 PDF（4 份：HF-OD / RIAWELC / MAW / weld-surface；由 `docs/datacards/*.md` 导出）
- [ ] 数据/代码访问 URL（GitHub + Zenodo DOI）+ 许可 + 托管与维护计划
- [ ] 复现材料：`requirements-lock.txt`、`docs/reproducibility.md`、结果 JSON/CSV、图脚本
- [ ] ML Reproducibility Checklist（`docs/submission/ml_reproducibility_checklist.md` 清掉 🟡）
- [ ] Broader Impact Statement（`docs/submission/broader_impact.md`）
- [ ] COI / 作者 profile / 致谢 / 经费（`docs/submission/coi.md` 填 ❓）
- [ ] 若发 arXiv：先导师确认；OpenReview 投稿号与 arXiv 注释互链
- [ ] 摘要首段写明 "data-centric evaluation audit"，关键词含 dataset audit / data leakage / benchmark evaluation

## 5. 待用户确认（阻塞发布，不阻塞实验）

1. GitHub 账号/组织、代码许可（MIT vs Apache-2.0）。
2. 作者列表/顺序/单位、导师是否同意投 DMLR、是否发 arXiv。
3. COI 与基金信息。