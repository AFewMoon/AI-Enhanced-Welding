# DMLR / OpenReview Submission Sheet

> Prepared 2026-12-27. Rolling deadline: 2027-02-05. Submission portal: OpenReview (DMLR; single-blind review). **Submitted 2026-12-27 19:00 CST**: OpenReview Paper #371, forum https://openreview.net/forum?id=SZsX2Ftqvr. The submission form was filled and submitted by the author; OpenReview Author Console confirms the entry under DMLR Authors (0 reviews, No Recommendation). **Revision 1 (Round 2) submitted around 21:50 CST** with the Round 2 corrected `paper/main.pdf`. **Revision 2 (Round 3) submitted 2026-12-27 around 22:35 CST**: uploaded rebuilt `paper/main.pdf` (29 pages; SHA-256 `9d7ee5014bd6234b95ab04ba9aaafcfb1992a701faf737e2f919b4e4a3fc5abd`), updated `Changes Since Last Submission` with R3-01–R3-11 corrections; the PDF downloaded from OpenReview matches the local file byte-for-byte. Title, abstract, competing-interests and human-subjects fields were left unchanged.

## 1. Core metadata

| Field | Value |
|---|---|
| Title | Split-Leakage Audits and Counterfactual Benchmarks for Welding ML Datasets |
| Author | Zeng Zirui (single author; Independent Researcher, Changsha, China) |
| E-mail | AFewMoon@163.com |
| ORCID | https://orcid.org/0009-0000-8803-9345 |
| OpenReview profile | `Zeng_Zirui1` |
| Corresponding author | Zeng Zirui |
| Conflicts / funding | No external funding; no competing interests; no collaboration, funding or competing relationship with the authors/maintainers of the four audited datasets (author-confirmed 2026-12-27) |
| Code | https://github.com/AFewMoon/AI-Enhanced-Welding （修复后的证据包以 `main` 内容提交 `2fc54a2` 为准；早期快照 Release `v1.0.0`: https://github.com/AFewMoon/AI-Enhanced-Welding/releases/tag/v1.0.0） |
| Code DOI | Zenodo v1.0.0 较早快照：https://doi.org/10.5281/zenodo.25683211 （concept DOI https://doi.org/10.5281/zenodo.25683210；record https://zenodo.org/records/25683211）。该快照不含 Round 2/3 修正；因 Zenodo 未登录且无 API token，未创建 v1.0.1、无新 DOI；修复后版本以 GitHub `main` 内容提交 `2fc54a2` 为准 |
| Manuscript | `paper/main.pdf` (29 pages, DMLR preprint style) |
| Chinese translation | `paper/main_zh.pdf` (25 pages, not for submission; internal reference) |
| Data cards | `paper/data_cards_en.pdf` (6 pages; standalone English data cards) |
| arXiv | Confirmed by author; ready package `paper/arxiv_submission_source.zip`, metadata `paper/arxiv_submission_metadata.md` |
| Keywords | data leakage, dataset auditing, evaluation methodology, welding defect detection, radiographic testing, process quality, counterfactual benchmarking |
| OpenReview submission | Paper #371, forum https://openreview.net/forum?id=SZsX2Ftqvr (submitted 2026-12-27 19:00 CST; Revision 1 Round 2 ~21:50 CST; Revision 2 Round 3 ~22:35 CST; status: under review) |
| OpenReview Revision PDF | `paper/main.pdf` (29 pages; SHA-256 `9d7ee5014bd6234b95ab04ba9aaafcfb1992a701faf737e2f919b4e4a3fc5abd`; downloaded OpenReview PDF matches local byte-for-byte) |

## 2. Abstract (plain text for the form)

Public welding and non-destructive-testing (NDT) datasets are increasingly used as fixed train/validation/test benchmarks, yet their splits are rarely audited for leakage: evaluated items that are duplicates, near-duplicates, or same-source siblings of training items. We present a dataset-agnostic split-leakage audit protocol and apply it to four public welding datasets spanning three modalities: optical weld-defect detection (HF-OD; 2,028 images), radiographic weld-defect classification (RIAWELC; 24,407 images), arc-welding process quality (MAW; 209,185 cycles in 68 runs), and a single-split surface-defect set (weld-surface; 90 images, audit-only). The protocol combines byte-exact hashing, perceptual-hash near-duplicate linking over a threshold grid, and source-group parsing from filenames and metadata. Three datasets permit cross-split audits: 45.2% of HF-OD test images share a fine-grained source family with training data and 57.1% are linked to training data within dHash distance 8; all 2,443 RIAWELC test files are byte-identical to training files and 100% of test images share a source radiograph with training data (109 radiographs, 29 plates); MAW's official run-level split has 0% run leakage, whereas a naive random cycle split has 100%. Counterfactual re-splitting benchmarks---changing only the split protocol---show that leakage removal reduces measured performance and destabilizes model rankings: HF-OD AP50 drops by 0.123--0.211 across four YOLO detectors (20/20 seeds positive; 68.7--145.7% ratio-of-means relative inflation); RIAWELC accuracy drops from 98.4% to 89.1% (radiograph-grouped) and 79.6% (plate-grouped), with crack recall falling from 97.1% to 87.1% under radiograph grouping and to 66.2% under plate grouping; on MAW, five repeated run-level splits have standard deviations of 0.135--0.175 macro-F1 and reorder models relative to the official split (Kendall tau = -0.47). A 400-pair blind annotation study shows that dHash <= 8 is high-precision but low-recall on optical images and uninformative on radiographs (76% uncertain), so audits should be metadata-first. Across 12 dataset--model points, exposure and ceiling-corrected inflation are rank-associated (Spearman rho = 0.82), but exposure alone does not determine inflation: at full exposure, headroom recovery still spans 26--86%. Code, audit cards, hashes, and recommended groupings are released under GPL-3.0-only; no third-party images are redistributed.

## 3. Broader Impact Statement (English form version)

**Positive impacts.**
1. *Measurement contribution.* The paper turns split leakage in industrial ML datasets into a reusable audit and counterfactual evaluation protocol (`leakbench`): byte-exact SHA-256 matching, dHash near-duplicate linking, source-family/run grouping, group-level clean splits, group-bootstrap confidence intervals, multi-seed reporting, and protocol cards. In safety-critical welding inspection and process-quality settings, inflated scores can mislead NDT model selection and deployment decisions. We quantify the inflation and rank reversals (Kendall tau as low as -0.47): HF-OD AP50 leakage-minus-clean differences are 0.123--0.211 and ratio-of-means relative inflation reaches 145.7%; RIAWELC four-class accuracy inflation is 9.3--18.8 percentage points and macro-F1 inflation is 9.9--19.4 points; MAW macro-F1 inflation is 7.9--26.0 points. Choosing a model from an unaudited leaderboard can therefore select a model that performs worse on genuinely new workpieces.
2. *Actionable outputs.* We release data cards for the four audited datasets (HF-OD, RIAWELC, MAW, weld-surface) with licences, known issues, recommended group-level protocols and prohibited uses. RIAWELC is represented only by split IDs/hashes and no images are redistributed, respecting the upstream repository's lack of a LICENSE file.
3. *Transferability.* The protocol is domain-agnostic and applies to medical imaging, remote sensing, microscopy and other data with source-family/patient/site grouping.

**Potential risks and mitigations.**
1. *Overgeneralisation:* the audit covers four public datasets, with three full counterfactual benchmarks and weld-surface as audit-only; GDXray is excluded. We restrict claims to auditable split protocols and report clean or non-auditable cases.
2. *Impact on dataset authors:* byte-identical RIAWELC train/test files are an objective fact, but we frame them as a common split-protocol pitfall rather than an accusation of misconduct, and offer group-level re-splitting and split-hash release as remedies.
3. *Licensing and privacy:* no new images are published; HF-OD is CC0-1.0, MAW and weld-surface are CC-BY-4.0 with attribution; RIAWELC is hash/ID-only; raw data are not redistributed. No new weld radiographs are collected.
4. *Evaluation overfitting:* all counterfactual protocols and the primary dHash threshold (<= 8) were fixed before the experiments; all datasets, including the clean MAW official split and single-split weld-surface, are reported.
5. *Compute and environment:* all experiments ran on one laptop RTX 5070 GPU (8 GB), about 20 GPU-hours total; no closed-source models were used.

**Misuse prevention.** Data cards and the appendix state that dHash <= 8 is only a pixel-level near-duplicate proxy and misses rephotographed, rotated or geometrically transformed semantic siblings (the blind study shows poor human-judgeability on RIAWELC). Users should combine recommended splits with source metadata.

## 4. DMLR questionnaire notes

- **Data-centric contribution:** introduces a split-leakage audit protocol and counterfactual re-splitting benchmarks for four welding/NDT datasets; releases hashes, split definitions, data cards and frozen results without redistributing restricted raw images.
- **Ethics / COI:** author-confirmed no external funding, no competing interests, and no collaboration/funding/competing relationship with the authors or maintainers of the four audited datasets.
- **Data and code availability:** code and audit artifacts at https://github.com/AFewMoon/AI-Enhanced-Welding (corrected package at `main` content commit `2fc54a2` or later, GPL-3.0-only); the earlier Zenodo v1.0.0 snapshot (version DOI https://doi.org/10.5281/zenodo.25683211; concept DOI https://doi.org/10.5281/zenodo.25683210) predates the Round 2/3 corrections and has no replacement DOI; raw datasets only from original sources listed in the data cards; RIAWELC hash/ID-only.
- **Reproducibility:** ML Reproducibility Checklist fully satisfied (`docs/submission/ml_reproducibility_checklist.md`); hardware, seeds, runtimes, model parameter counts and commands are in `paper/main.pdf` Appendix D and `docs/reproducibility.md`.
- **Suggested reviewers / AC:** none specified by the author; assign from the pool if the form requires or permits.
- **Licence:** code GPL-3.0-only; data cards and manuscript text are provided by the author for submission; dataset licences are listed per card.

## 5. Pre-submission checklist

- [x] Author identity, affiliation, e-mail, ORCID and OpenReview profile verified (2026-12-27)
- [x] COI / funding / dataset-author relationship confirmed and documented
- [x] English manuscript rebuilt (29 pages, no LaTeX warnings)
- [x] Standalone data cards PDF (6 pages, clean compile)
- [x] ML Reproducibility Checklist all items satisfied
- [x] Broader Impact Statement aligned with final numbers
- [x] GitHub repository pushed; corrected main content commit `2fc54a2` (metadata/docs follow-up commits on main); tag `v1.0.0` and GitHub Release remain on the earlier snapshot
- [x] Zenodo v1.0.0 archived: https://doi.org/10.5281/zenodo.25683211 (concept DOI https://doi.org/10.5281/zenodo.25683210; GPL-3.0-only; ORCID verified on record); re-checked 2026-12-27: not logged in and no API token, so no v1.0.1/new DOI — paper and docs state that the corrected package is GitHub `main` commit `2fc54a2` or later and Zenodo v1.0.0 is an earlier snapshot without the Round 2/3 fixes
- [x] arXiv source package rebuilt from the Round 3 manuscript and verified (29 pages, 12 tables, 6 figures; no warnings)
- [ ] arXiv upload/submission: `afewmoon@163.com` is not registered with arXiv (reset e-mail invalid); registration page rechecked 2026-12-27 22:35 CST still returns “410 Registration is blocked temporarily until Dec 28th”; `/submit` and `/user/edit` redirect to login; create account via https://arxiv.org/user/edit after Dec 28, then upload `paper/arxiv_submission_source.zip`
- [x] DMLR OpenReview form filled and submitted (2026-12-27 19:00 CST; Paper #371, https://openreview.net/forum?id=SZsX2Ftqvr); Revision 2 (Round 3) submitted around 22:35 CST