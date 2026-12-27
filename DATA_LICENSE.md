# Data licences and redistribution policy

This repository contains **code, audit results, hashes and derived statistics only**. No raw dataset images or tables are redistributed. The code is licensed under GPL-3.0-only; each dataset remains under its original licence.

| Dataset | Task / modality | Original source | Licence | What this repo includes |
|---|---|---|---|---|
| HF welding-defect-od (`hf-od`) | 3-class object detection / images | Hugging Face dataset `hf-welding-defect-od` snapshot | CC0-1.0 | Audit JSON, leak card, `deep.csv` results |
| RIAWELC | 4-class weld-defect classification / X-ray PNG (24,407) | https://github.com/stefyste/RIAWELC (19-part RAR under `Dataset_partitioned/`) | Authors state "freely released"; repository has **no LICENSE file** | Audit JSON, leak card, per-file IDs + sha256 + dHash + family IDs (`experiments/leakbench/results/riawelc/file_hashes.json`), split-level probe results. **No images, no thumbnails.** |
| Metal Arc Welding (`metal-arc-welding`, MAW) | Weld process quality / tabular time series (209,185 cycles, 68 runs) | Zenodo, DOI 10.5281/zenodo.10017718 (record version 2; concept DOI 10.5281/zenodo.7023253) | CC-BY-4.0 | Audit/baseline/protocol-matrix JSON results only |
| Weld Surface Defect Detection (`weld-surface-defect-yolo`) | Object detection / images (90-image test split) | Zenodo 17402019 (`Final_Dataset_YOLO_Test.zip`) | CC-BY-4.0 | Audit JSON (audit-only, single split), leak card |
| GDXray Welds | X-ray weld series | Mery et al., JNDE 2015 | Free for research/education; **redistribution forbidden** | Not downloaded, not included |

## Required citations for the datasets

- **RIAWELC**: B. Totino, F. Spagnolo, S. Perri, "RIAWELC: A Novel Dataset of Radiographic Images for Automatic Weld Defects Classification", ICMECE 2022; S. Perri, F. Spagnolo, F. Frustaci, P. Corsonello, "Welding Defects Classification Through a Convolutional Neural Network", Manufacturing Letters.
- **MAW**: see the Zenodo record 10.5281/zenodo.10017718 for the author list and required attribution (CC-BY-4.0).
- **weld-surface**: see Zenodo record 17402019 for the author list and required attribution (CC-BY-4.0).
- **HF-OD**: CC0-1.0, attribution not required but the Hugging Face dataset page should be cited.

## Notes for re-users

1. Do not redistribute RIAWELC images or crops derived from them (including annotation thumbnails); obtain the archive directly from the original GitHub repository.
2. The file `experiments/leakbench/results/riawelc/file_hashes.json` contains only relative file identifiers, SHA-256 digests, perceptual dHash values and parsed family IDs. It is sufficient to reconstruct the official and recommended splits without any pixel data.
3. The blind-annotation raw votes (`experiments/leakbench/annotation/answers.csv`) were provided by the author (Zeng Zirui) and are released with the code for auditability.