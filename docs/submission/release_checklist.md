# 发布清单：GitHub + Zenodo + OpenReview（E7 / 写稿前门禁）

## 1. 可以发布的（许可允许）

| 内容 | 位置 | 许可/说明 |
|---|---|---|
| 全部代码（leakbench / detbench / arcweld / clsbench / weldbench） | `experiments/*/src/`、`experiments/*/README.md` | 仓库根 `LICENSE`：**GPL-3.0-only**（已定） |
| 审计结果、汇总 JSON/CSV、图 | `experiments/*/results/`（不含权重、predictions/runs 大量中间件） | 随代码许可 |
| 数据卡 | `docs/datacards/*.md`、`data_cards_en.tex`、`data_cards_en.pdf`（6 页独立数据卡） | CC-BY-4.0 |
| 复现文档、锁版本 | `docs/reproducibility.md`、`requirements-lock.txt` | 随代码许可 |
| 划分清单/哈希 | HF-OD（CC0）：可发推荐划分 ID 列表；RIAWELC：**只发文件 sha256/dHash 与划分 ID**（不发图）；MAW（CC-BY-4.0）：发 run 划分表并署名；weld-surface：发审计卡 | 见 `docs/datacards/README.md` 许可对照 |
| 论文源文件/图表脚本 | 主项目 `paper/`（英文母版：`main.tex`/`main.pdf`，29 页；中文翻译版：`main_zh.tex`/`main_zh.pdf`，25 页；`references.bib`、`figures/`、`scripts/make_paper_figs.py`；以及独立数据卡与 arXiv 包；**未纳入本发布仓库**，投稿前决定是否公开） | 随代码许可 |

## 2. 禁止发布 / 不纳入 git 的

- `data/`（所有原始与处理数据，1.3 GB+）；`.venv/`；`experiments/*/models/*.pth`、`*.pt`（权重可下载重建）；`experiments/detbench/runs/`、`predictions/` 等中间产物；`.tmp/`。
- RIAWELC 任何原始图像或缩略图（无 LICENSE；`experiments/leakbench/annotation/pairs/` 下的缩略图也**不发布**，盲评页仅本地用）。
- GDXray 任何图像（未下载、未分发）。
- 个人路径/账号信息（`.tmp/*.log` 中的本机路径）。

## 3. GitHub / Zenodo 归档

- [x] 仓库根 `LICENSE`（GPL-3.0-only）+ `DATA_LICENSE.md` + `.gitignore`（原始数据、权重、runs、annotation/pairs 缩略图均已排除）。
- [x] 公开仓库已创建并推送 main：https://github.com/AFewMoon/AI-Enhanced-Welding （2026-12-27，SHA-256 object format）。
- [x] 打 tag `v1.0.0` 并创建 GitHub Release：https://github.com/AFewMoon/AI-Enhanced-Welding/releases/tag/v1.0.0 （2026-12-27；tag 指向 `c5975fb`，未移动）。Round 2 与 Round 3 的论文/公开文档/结果修正已提交并推送至 `main`（Round 3 内容提交 `2fc54a2`，后续仅补投稿元数据）；`v1.0.0` 标签不包含这些修正。
- [x] Zenodo 早期归档得 DOI（2026-12-27）：版本 DOI https://doi.org/10.5281/zenodo.25683211 （v1.0.0，记录 https://zenodo.org/records/25683211 ，GPL-3.0-only，ORCID 已写入）；概念 DOI https://doi.org/10.5281/zenodo.25683210 。2026-12-27 复查：本地 Edge 打开 Zenodo 记录页显示未登录（`Log in`），本机也无 Zenodo API token，无法创建 v1.0.1 或取得新 DOI；因此**不编造新 DOI**，论文与公开文档已改为声明“修复后的证据包以 GitHub `main` 内容提交 `2fc54a2`（或之后）为准；Zenodo v1.0.0 是较早快照，不含 Round 2/3 修正”。
- [ ] 在干净目录按 `docs/reproducibility.md` §4 重跑主表/主图（或 `run_all --smoke`）留证据。**未执行完整干净目录重跑**；Round 3 仅修复并静态核对复现命令与说明（E3 需写入新 `deep_rerun.csv` 再替换 `deep.csv`），未伪造运行记录。
- [x] 提交前许可复核（2026-12-27）：`git ls-files` 116 个跟踪文件，图像/数据文件仅为图表与 `file_hashes.json`（4.3 MB 哈希表），无原始数据集图像、无 `.pt/.pth/.onnx` 权重；新增数据卡为 PDF/TeX；`LICENSE`（GPL-3.0-only）与 `DATA_LICENSE.md` 保持一致。

## 4. DMLR / OpenReview 提交包（2027-02-05 前）

- [x] 正文初稿 PDF：`paper/main.pdf`（DMLR LaTeX 模板，29 页，single-blind；署名 Zeng Zirui，独立研究者 Independent Researcher，邮箱 AFewMoon@163.com）
- [x] 中文翻译版 PDF：`paper/main_zh.pdf`（25 页，与英文母版同步；改动英文后需同步更新 `main_zh.tex` 并重编译）
- [x] 数据卡英文版：`paper/data_cards_en.pdf`（6 页，源 `paper/data_cards_en.tex`；亦在 `release/AI-Enhanced-Welding/docs/datacards/`）
- [x] 数据/代码访问 URL（GitHub：https://github.com/AFewMoon/AI-Enhanced-Welding ，修复后内容以 `main` 提交 `2fc54a2` 为准；早期 Release `v1.0.0`）+ 许可 + 托管与维护计划；Zenodo DOI https://doi.org/10.5281/zenodo.25683211 （v1.0.0，较早快照；概念 DOI https://doi.org/10.5281/zenodo.25683210）已按上述关系写回
- [x] 复现材料：`requirements-lock.txt`、`docs/reproducibility.md`、结果 JSON/CSV、图脚本、冻结结果文件
- [x] ML Reproducibility Checklist（`docs/submission/ml_reproducibility_checklist.md` 全部 ✅；论文 Appendix D 已补模型参数量）
- [x] Broader Impact Statement（`docs/submission/broader_impact.md` 已按最终数字重写并与论文 §7 对齐）
- [x] COI / ORCID / 经费确认：作者 2026-12-27 确认无外部资助、无竞争利益、与 4 个被审计数据集作者/维护者无合作/资助/竞争关系；ORCID `0009-0000-8803-9345` 已写入论文作者块与 `CITATION.cff`（`docs/submission/coi.md` 已无 ❓）
- [x] 发 arXiv：已确认发预印本；`paper/arxiv_submission/`（干净源码，无警告）、`paper/arxiv_submission_source.zip`、`paper/arxiv_submission_metadata.md` 已按 Round 3 修订重建
- [x] 摘要首段写明 "data-centric evaluation"，关键词含 dataset audit / data leakage / benchmark evaluation
- [x] DMLR / OpenReview 投稿已提交（2026-12-27 19:00 CST）：Paper #371，https://openreview.net/forum?id=SZsX2Ftqvr ；Author Console 已显示投稿，0 reviews / No Recommendation。随后完成两次 Revision：Round 2 修正版约 21:50 CST；Round 3 修正版 2026-12-27 约 22:35 CST（重建 `paper/main.pdf` 29 页，SHA-256 `9d7ee5014bd6234b95ab04ba9aaafcfb1992a701faf737e2f919b4e4a3fc5abd`；OpenReview 下载 PDF 与本地哈希一致；`Changes Since Last Submission` 已列 R3 修正）。
- [ ] arXiv 上传/提交：`afewmoon@163.com` 尚未注册 arXiv（arXiv 邮件确认该地址不在注册用户中）；arXiv 注册页当前提示 “410 Registration is blocked temporarily until Dec 28th”；待注册开放后通过 https://arxiv.org/user/edit 注册并登录，再上传 `paper/arxiv_submission_source.zip`

## 5. 待用户确认（不阻塞实验与初稿）

1. ~~作者单位、公开联系邮箱~~（已填：Independent Researcher；AFewMoon@163.com）；~~ORCID~~（已填：`https://orcid.org/0009-0000-8803-9345`）。
2. ~~是否发 arXiv 及预印本安排~~（作者确认发 arXiv；arXiv 源码包与元数据已备）。
3. ~~COI 与基金信息~~（作者 2026-12-27 确认：无外部资助、无竞争利益，与数据集作者无合作/资助/竞争关系）。
4. OpenReview profile 已提供（`Zeng_Zirui1`）；DMLR 投稿已于 2026-12-27 提交（Paper #371，https://openreview.net/forum?id=SZsX2Ftqvr）。