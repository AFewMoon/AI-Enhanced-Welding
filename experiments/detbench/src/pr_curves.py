"""绘制 Defect 类 PR 曲线（IoU=0.5），输入 results/predictions/<protocol>/*.json。

用法：
    python src/pr_curves.py --protocol families --out results/figures/pr_families.png
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import common as C
import classical as K
import eval as E


def pr_curve(preds: dict, gts: dict, iou_thr: float = 0.5):
    img_ids = sorted(gts)
    gt_c = {i: np.array([[b[2], b[3], b[4], b[5]] for b in gts[i] if int(b[0]) == 2], dtype=np.float32)
            for i in img_ids}
    npos = sum(len(v) for v in gt_c.values())
    dets = []
    for i in img_ids:
        for b in preds.get(i, []):
            if int(b[0]) == 2:
                dets.append((float(b[1]), i, np.array(b[2:], dtype=np.float32)))
    dets.sort(key=lambda t: -t[0])
    used = {i: np.zeros(len(gt_c[i]), dtype=bool) for i in img_ids}
    tp = np.zeros(len(dets), dtype=np.float32)
    for k, (_, i, box) in enumerate(dets):
        g = gt_c[i]
        if len(g) == 0:
            continue
        ious = E.iou_matrix(box[None, :], g)[0]
        order = np.argsort(-ious)
        for gi in order:
            if ious[gi] < iou_thr:
                break
            if not used[i][gi]:
                used[i][gi] = True
                tp[k] = 1
                break
    if npos == 0:
        return np.array([0.0]), np.array([0.0])
    ctp = np.cumsum(tp)
    cfp = np.cumsum(1 - tp)
    rec = ctp / npos
    prec = ctp / np.maximum(ctp + cfp, 1e-9)
    return rec, prec


def main():
    ap = argparse.ArgumentParser(description="PR 曲线")
    ap.add_argument("--protocol", default="families", choices=C.PROTOCOLS)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    out = args.out or (C.RESULTS / "figures" / f"pr_{args.protocol}.png")
    out.parent.mkdir(parents=True, exist_ok=True)
    root = C.PROCESSED / args.protocol
    test_gts, _ = K.load_gts(root / "test" / "images", root / "test" / "labels")
    pdir = C.RESULTS / "predictions" / args.protocol
    files = sorted(pdir.glob("*.json")) if pdir.exists() else []
    fig, ax = plt.subplots(figsize=(6.4, 5.2))
    n = 0
    for f in files:
        preds = json.load(open(f, encoding="utf-8"))
        rec, prec = pr_curve(preds, test_gts)
        ax.plot(rec, prec, lw=1.4, label=f.stem.replace("classical_", "C-"))
        n += 1
    ax.set_xlabel("Recall (Defect)")
    ax.set_ylabel("Precision")
    ax.set_title(f"PR @IoU0.5 — {args.protocol} (Test)")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.grid(alpha=0.3)
    if n:
        ax.legend(fontsize=7, loc="lower left")
    fig.tight_layout()
    fig.savefig(out, dpi=160)
    print(f"写入 {out}（{n} 条曲线）")


if __name__ == "__main__":
    main()
