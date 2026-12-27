# Split-Leakage Audits and Counterfactual Benchmarks for Welding ML Datasets

**Author:** Zeng Zirui · **License:** GPL-3.0-only (code) · **Archive:** the corrected package (Round 2–3 fixes) is on `main` at commit `2fc54a2` or later; the earlier `v1.0.0` snapshot is archived on Zenodo, DOI [10.5281/zenodo.25683211](https://doi.org/10.5281/zenodo.25683211) (concept DOI [10.5281/zenodo.25683210](https://doi.org/10.5281/zenodo.25683210)), and does not include those fixes · **Status:** research code accompanying a manuscript (target venue: *Journal of Data-centric Machine Learning Research*, DMLR).

This repository is the code-and-evidence package for a data-centric measurement study of **split leakage in public welding / NDT datasets**. It contains (i) a dataset-agnostic audit toolkit (`leakbench`), (ii) audits of four public datasets across three modalities (image detection, radiographic classification, tabular/time-series process quality), (iii) counterfactual re-splitting benchmarks on three of them, and (iv) a validation study of the audit instrument itself. **No raw dataset images are redistributed here** — see [Data licensing](#data-licensing--red-lines).

## Headline findings

| Dataset | Task / modality | Main leakage evidence | Counterfactual score drop when leakage is removed |
|---|---|---|---|
| **HF-OD** (`hf-welding-defect-od`) | 3-class detection, 2,028 images | family-fine item leak: 38.9% valid / 45.2% test; dHash≤8 nearest-train: 53.7% / 57.1% | YOLO11n/8n/11s/8s, 5 seeds: official − families = **+0.123 / +0.127 / +0.146 / +0.211 AP50** (20/20 seeds positive; ratio-of-means relative inflation 68.7–145.7%; mean per-seed relative inflation 79.3–156.8%); default random split preserving the official split sizes (1,619 / 283 / 126; 79.8% / 14.0% / 6.2%) is even worse (0.447–0.521 AP50 vs 0.144–0.184 clean) |
| **RIAWELC** | 4-class X-ray classification, 24,407 images | **all 2,443 official test PNGs are byte-identical to training files**; only 109 source radiographs / 29 plates exist — 100% radiograph-level overlap across official splits | Frozen ResNet-18 + logistic probe: official test **98.4%** acc → radiograph-grouped 5-fold **89.1%** (3-seed mean; −9.3 pp) → plate-grouped 5-fold **79.6%** (−18.8 pp); macro-F1 −9.85 / −19.40 pp; CR recall 97.1% → 87.1% (radiograph) → 66.2% (plate), LP 98.9% → 80.0% → 68.4% |
| **MAW** (`metal-arc-welding`) | weld process quality, 209,185 cycles / 68 runs | official run split: 0% leakage; naive random cycle split: **100%** of test cycles come from runs seen in training | 6 models × 4 protocols (`protocol_matrix.json`): random-cycle split inflates macro-F1 by +5.9 to +14.3 pp relative to the official run split and +7.9 to +26.0 pp (+11.4–43.4% relative) relative to 5 repeated run-level splits; rankings flip (random-cycle vs repeated clean τ = −0.733, 13/15 pairs; official vs repeated clean τ = −0.467, 11/15 pairs) |
| **weld-surface** | detection, 90 images, single test split | audit-only (no cross-split leakage computable) | — |

**E2 instrument validity (400-pair blind annotation, author-labelled):** on HF-OD the human “same-source” rate is monotone in dHash distance (100% at ≤4 → 79.5% at 5–8 → 33.3% at >16); dHash≤8 is a high-precision / low-recall near-duplicate detector (P=0.90, R=0.55 on 186 effective answers). On RIAWELC, 76% of pairs were marked “uncertain” — a finding in itself: visual dHash calibration is only valid for the photographic HF-OD domain; RIAWELC leakage is established via filename/metadata families instead.

**E6 exposure–inflation (12 dataset×model–metric points):** leakage exposure and ceiling-corrected score inflation are positively rank-associated (Spearman ρ = 0.82, p ≈ 0.001; raw relative inflation ρ = −0.82, confounded by a ceiling effect on already-high clean baselines). The 12 points occupy only two exposure levels (0.452 for HF-OD and 1.0 for MAW/RIAWELC), so this is a descriptive rank association, not an estimated dose–response slope; exposure alone does not pin down inflation (25.7–85.9% headroom recovery at full exposure).

## Repository layout

```
LICENSE                       GPL-3.0-only (full text)
DATA_LICENSE.md               dataset licences and what may / may not be redistributed
CITATION.cff                  how to cite
requirements-lock.txt         frozen Python environment (Python 3.11)

docs/
  datacards/                  datasheets/data cards per dataset (HF-OD, RIAWELC, MAW, weld-surface)
  research/06-leakage-audit.md  full E1–E6 research note with all numbers
  submission/                 broader impact, COI, reproducibility checklist, release checklist
  reproducibility.md          environment, seeds, hardware, re-run instructions

experiments/
  leakbench/                  audit toolkit + audits + annotation study + dose-response
    src/core.py               sha256, dHash, union-find thresholds, nearest-reference shares
    src/adapters.py           HF-OD, RIAWELC, weld-surface adapters
    src/maw.py                MAW official run split vs random-cycle split (10 seeds)
    src/run_all.py            one-command audit → results/cross_audit.json
    src/make_cards.py         audit.json → leak_card.md
    src/make_fig_matrix.py    → results/fig10_leakage_matrix.png
    src/make_annotation.py    blind annotation pack builder (E2)
    src/score_annotation.py   threshold precision/recall/F1 (E2)
    src/annot_breakdown.py    per-dataset & uncertainty breakdown (E2)
    src/make_dose_response.py exposure vs inflation (E6)
    src/smoke_check.py        fast self-check
    results/                  cross_audit.json, <dataset>/audit.json, leak_cards/, E2_SUMMARY.md,
                              annotation_validity*.json, dose_response.json, fig9/fig10 PNGs,
                              riawelc/file_hashes.json  (split IDs + sha256/dHash only — NO images)
    annotation/               manifest.json, index.html, answers.csv (thumbnail images NOT included)

  detbench/                   HF-OD YOLO detection benchmark (E3: multi-seed + random_item control)
    src/deep.py               training/eval driver with --seeds, --protocol, local weights
    src/make_random_split.py  random-item split preserving official sizes (1,619 / 283 / 126)
    src/analyze_seeds.py      mean±sd, Δ, bootstrap, Kendall τ/rank flips → seed_summary.json + figs
    results/                  deep.csv (52 runs), seed_summary.json, E3_SEED_SUMMARY.md, figs

  clsbench/                   RIAWELC frozen-feature linear-probe counterfactual (E4)
    src/features.py           frozen ImageNet ResNet-18 512-d embeddings
    src/probe.py              official vs radiograph-grouped 5-fold vs plate-grouped 5-fold
    results/                  probe.json, E4_SUMMARY.md, probe_oof.npz, features meta

  arcweld/                    MAW process-quality protocol matrix (E5)
    src/baseline.py           official run split (A) vs random cycle split (B), logreg/HGB/CNN
    src/deep.py               TCN / tiny Transformer / ResNet-1D / CNN-1D on protocol A + 5-fold run CV
    src/protocol_matrix.py    logreg/HGB on the same 5-fold run CV + 5 repeated run-level splits
    src/deep_repeats.py       deep models on repeated run-level splits and protocol B
    src/protocol_matrix_summary.py  unified protocol_matrix.json + fig8_protocol_forest.png
    results/                  audit.json, baseline.json, deep.json, protocol_matrix*.json, figures

  weldbench/                  earlier exploratory audit/kNN/sandbox scripts (kept for provenance)
```

## Quickstart (re-running from scratch)

Requirements: Python 3.11, packages in `requirements-lock.txt` (numpy, pandas, Pillow, scikit-learn, matplotlib, torch/torchvision, ultralytics). A GPU (≥8 GB) is only needed for E3/E4/E5-deep; leakbench is CPU-only.

Raw datasets are **not** shipped. Download them from their original sources and place under `data/raw/`:

| Dataset | Source | Expected local path (used by scripts) |
|---|---|---|
| HF-OD | Hugging Face `hf-welding-defect-od` snapshot | `data/raw/hf-welding-defect-od/snapshot/{train,valid,test}/images/` |
| RIAWELC | https://github.com/stefyste/RIAWELC (19-part RAR under `Dataset_partitioned/`) | `data/raw/riawelc/extracted/DB - Copy/{training,validation,testing}/{Difetto1,Difetto2,Difetto4,NoDifetto}/` |
| MAW | Zenodo DOI 10.5281/zenodo.10017718 (CSV) | `data/raw/metal-arc-welding/` |
| weld-surface | Zenodo 17402019 (`Final_Dataset_YOLO_Test.zip`) | `data/raw/weld-surface-defect-yolo/` |

Then, from the repository root:

```bash
# E1 — cross-dataset leakage audit (4 datasets) → results/cross_audit.json, leak cards, Fig. 10
python experiments/leakbench/src/run_all.py --datasets hf-od weld-surface maw riawelc
python experiments/leakbench/src/make_cards.py
python experiments/leakbench/src/make_fig_matrix.py

# E2 — score the blind annotation (answers.csv already included) + breakdown
python experiments/leakbench/src/score_annotation.py
python experiments/leakbench/src/annot_breakdown.py

# E3 — HF-OD multi-seed detection benchmark
# deep.csv (52 rows) is shipped for inspection; do NOT rerun in place without care:
# deep.py appends rows, while --resume skips all 52 shipped rows. For a clean rerun,
# write to a fresh --rows file with all seeds, verify 52 unique rows, then back up
# deep.csv and replace it (analyze_seeds.py reads deep.csv).
python experiments/detbench/src/deep.py --models yolo11n yolov8n yolo11s yolov8s \
       --protocol both --seeds 0,1,2,3,4 --epochs 30 \
       --rows experiments/detbench/results/deep_rerun.csv
python experiments/detbench/src/deep.py --models yolo11n yolov8n yolo11s yolov8s \
       --protocol random_item --seeds 0,1,2 --epochs 30 \
       --rows experiments/detbench/results/deep_rerun.csv
python experiments/detbench/src/analyze_seeds.py

# E4 — RIAWELC frozen-feature probe (official vs radiograph-/plate-grouped 5-fold)
python experiments/clsbench/src/features.py
python experiments/clsbench/src/probe.py

# E5 — MAW protocol matrix
python experiments/arcweld/src/protocol_matrix.py --part both
python experiments/arcweld/src/deep_repeats.py --part repeated
python experiments/arcweld/src/deep_repeats.py --part protocol_b --b-seeds 0
python experiments/arcweld/src/protocol_matrix_summary.py

# E6 — exposure vs inflation
python experiments/leakbench/src/make_dose_response.py
```

Scripts resolve paths relative to the repository root (`experiments/.../src/../../..`). Seeds, hardware, and exact commands are documented in `docs/reproducibility.md` and `docs/research/06-leakage-audit.md`.

## Data licensing & red lines

| Dataset | Licence | Redistribution in this repo |
|---|---|---|
| HF-OD | CC0-1.0 | images not included |
| RIAWELC | “freely released” by authors; repository has **no LICENSE file** | **no images, no thumbnails**; only per-file IDs + sha256 + dHash + family IDs (`experiments/leakbench/results/riawelc/file_hashes.json`) |
| MAW | CC-BY-4.0 (Zenodo 10017718; cite Zenodo DOI 10.5281/zenodo.7023253) | raw data not included |
| weld-surface | CC-BY-4.0 (Zenodo 17402019) | raw data not included |
| GDXray | research/education only, redistribution forbidden | not downloaded, not included |

The blind-annotation thumbnails under `experiments/leakbench/annotation/pairs/` are intentionally **excluded** from version control because they contain RIAWELC image crops. `manifest.json`, `index.html` and `answers.csv` are included so the instrument and the raw votes are auditable.

## Citation

```bibtex
@misc{zeng2026repo,
  author       = {Zeng, Zirui},
  title        = {Split-Leakage Audits and Counterfactual Benchmarks for Welding ML Datasets: Code and Evidence Package},
  year         = {2026},
  publisher    = {Zenodo},
  version      = {v1.0.0},
  doi          = {10.5281/zenodo.25683211},
  url          = {https://github.com/AFewMoon/AI-Enhanced-Welding},
  note         = {GPL-3.0-only; v1.0.0 archive is an earlier snapshot; corrected package on GitHub main at commit 2fc54a2 or later}
}
```

See `CITATION.cff` for a machine-readable record.

## Licence

Code and documentation in this repository are released under the **GNU General Public License v3.0 only** (`GPL-3.0-only`, see `LICENSE`). Third-party datasets remain under their own licences (`DATA_LICENSE.md`).