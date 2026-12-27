# 发布清单：GitHub + Zenodo + OpenReview（E7 / 写稿前门禁）

## 1. 可以发布的（许可允许）

| 内容 | 位置 | 许可/说明 |
|---|---|---|
| 全部代码（leakbench / detbench / arcweld / clsbench / weldbench） | `experiments/*/src/`、`experiments/*/README.md` | 仓库根 `LICENSE`：**GPL-3.0-only**（已定） |
| 审计结果、汇总 JSON/CSV、图 | `experiments/*/results/`（不含权重、predictions/runs 大量中间件） | 随代码许可 |
| 数据卡 | `docs/datacards/*.md`（可导 PDF 作为 DMLR 数据集文档） | CC-BY-4.0 |
| 复现文档、锁版本 | `docs/reproducibility.md`、`requirements-lock.txt` | 随代码许可 |
| 划分清单/哈希 | HF-OD（CC0）：可发推荐划分 ID 列表；RIAWELC：**只发文件 sha256/dHash 与划分 ID**（不发图）；MAW（CC-BY-4.0）：发 run 划分表并署名；weld-surface：发审计卡 | 见 `docs/datacards/README.md` 许可对照 |
| 论文源文件/图表脚本 | 主项目 `paper/`（英文母版：`main.tex`/`main.pdf`，29 页；中文翻译版：`main_zh.tex`/`main_zh.pdf`，24 页；`references.bib`、`figures/`、`scripts/make_paper_figs.py`；**未纳入本发布仓库**，投稿前决定是否公开） | 随代码许可 |

## 2. 禁止发布 / 不纳入 git 的

- `data/`（所有原始与处理数据，1.3 GB+）；`.venv/`；`experiments/*/models/*.pth`、`*.pt`（权重可下载重建）；`experiments/detbench/runs/`、`predictions/` 等中间产物；`.tmp/`。
- RIAWELC 任何原始图像或缩略图（无 LICENSE；`experiments/leakbench/annotation/pairs/` 下的缩略图也**不发布**，盲评页仅本地用）。
- GDXray 任何图像（未下载、未分发）。
- 个人路径/账号信息（`.tmp/*.log` 中的本机路径）。

## 3. GitHub / Zenodo 归档

- [x] 仓库根 `LICENSE`（GPL-3.0-only）+ `DATA_LICENSE.md` + `.gitignore`（原始数据、权重、runs、annotation/pairs 缩略图均已排除）。
- [x] 公开仓库已创建并推送 main：https://github.com/AFewMoon/AI-Enhanced-Welding （2026-12-27，SHA-256 object format）。
- [ ] 打 tag `v1.0` 并创建 GitHub Release；关联 Zenodo → 触发归档 → 得 DOI；把 DOI 写进 `README.md`、数据卡、论文 Data/Code Availability。
- [ ] 在干净目录按 `docs/reproducibility.md` §4 重跑主表/主图（或 `run_all --smoke`）留证据。

## 4. DMLR / OpenReview 提交包（2027-02-05 前）

- [x] 正文初稿 PDF：`paper/main.pdf`（DMLR LaTeX 模板，29 页，single-blind；署名 Zeng Zirui，单位 College of Electrical and Information Engineering, Hunan University，邮箱 AFewMoon@hnu.edu.cn）
- [x] 中文翻译版 PDF：`paper/main_zh.pdf`（24 页，与英文母版同步；改动英文后需同步更新 `main_zh.tex` 并重编译）
- [ ] 数据卡英文版（论文 Appendix B 已含四数据集 documentation/audit summary；独立数据卡 PDF 待整理）
- [ ] 数据/代码访问 URL（GitHub + Zenodo DOI）+ 许可 + 托管与维护计划
- [x] 复现材料：`requirements-lock.txt`、`docs/reproducibility.md`、结果 JSON/CSV、图脚本、冻结结果文件
- [ ] ML Reproducibility Checklist（`docs/submission/ml_reproducibility_checklist.md` 清掉剩余 🟡）
- [ ] Broader Impact Statement（`docs/submission/broader_impact.md`，正文已有 Broader Impact 段）
- [ ] COI / ORCID（如需）/ 导师与共作者确认 / 经费确认（`docs/submission/coi.md` 与 `paper/submission_todo.md` 填剩余 ❓；单位与邮箱已填）
- [ ] 若发 arXiv：先导师确认；OpenReview 投稿号与 arXiv 注释互链
- [x] 摘要首段写明 "data-centric evaluation"，关键词含 dataset audit / data leakage / benchmark evaluation

## 5. 待用户确认（不阻塞实验与初稿）

1. ~~作者单位、公开联系邮箱~~（已填：College of Electrical and Information Engineering, Hunan University；AFewMoon@hnu.edu.cn）；ORCID（如需）待定。
2. 导师/合作者是否为共同作者、是否同意投 DMLR、是否发 arXiv。
3. COI 与基金信息（如无则写 "no external funding" / "none"）。
4. OpenReview 账号 profile 与最终点击提交。