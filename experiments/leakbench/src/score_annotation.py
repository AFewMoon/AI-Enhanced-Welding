"""人工盲评结果 → dHash 阈值校准指标。

输入：
  annotation/manifest.json
  annotation/answers.csv   （pair_id,answer；1=同源，0=不同源，?=不确定）
输出：
  results/annotation_validity.json
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ANN = HERE.parent / "annotation"
OUT = HERE.parent / "results" / "annotation_validity.json"
THRESHOLDS = list(range(0, 17))


def main() -> None:
    manifest = json.loads((ANN / "manifest.json").read_text(encoding="utf-8"))
    ans_path = ANN / "answers.csv"
    if not ans_path.exists():
        sys.exit(f"缺少 {ans_path}；请先在浏览器里完成盲评并导出 answers.csv")
    answers = {}
    with open(ans_path, encoding="utf-8-sig", newline="") as fh:
        for row in csv.DictReader(fh):
            v = (row.get("answer") or "").strip()
            if v in ("0", "1"):
                answers[row["pair_id"]] = int(v)
            elif v == "?":
                answers[row["pair_id"]] = None
    rows = []
    for m in manifest:
        if m["pair_id"] in answers and answers[m["pair_id"]] is not None:
            rows.append({"pair_id": m["pair_id"], "dataset": m["dataset"],
                         "dist": int(m["dist"]), "y": answers[m["pair_id"]]})
    y = np.array([r["y"] for r in rows], dtype=int)
    d = np.array([r["dist"] for r in rows], dtype=int)
    if len(y) == 0:
        sys.exit("没有有效答案（0/1）")
    curve = []
    best_f1 = {"f1": -1}
    best_ba = {"balanced_accuracy": -1}
    for t in THRESHOLDS:
        pred = (d <= t).astype(int)
        tp = int(((pred == 1) & (y == 1)).sum())
        fp = int(((pred == 1) & (y == 0)).sum())
        fn = int(((pred == 0) & (y == 1)).sum())
        tn = int(((pred == 0) & (y == 0)).sum())
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        spec = tn / (tn + fp) if tn + fp else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        ba = 0.5 * (rec + spec)
        item = {"threshold": t, "tp": tp, "fp": fp, "fn": fn, "tn": tn,
                "precision": round(prec, 4), "recall": round(rec, 4),
                "specificity": round(spec, 4), "f1": round(f1, 4),
                "balanced_accuracy": round(ba, 4)}
        curve.append(item)
        if f1 > best_f1.get("f1", -1):
            best_f1 = item
        if ba > best_ba.get("balanced_accuracy", -1):
            best_ba = item
    bins = [(0, 4), (5, 8), (9, 12), (13, 16), (17, 64)]
    bin_stats = []
    for lo, hi in bins:
        sel = (d >= lo) & (d <= hi)
        bin_stats.append({"bin": f"{lo}-{hi}", "n": int(sel.sum()),
                          "positive_rate": round(float(y[sel].mean()), 4) if sel.any() else None})
    datasets = {}
    for ds in sorted(set(r["dataset"] for r in rows)):
        sel = np.array([r["dataset"] == ds for r in rows])
        datasets[ds] = {"n": int(sel.sum()),
                        "positive_rate": round(float(y[sel].mean()), 4),
                        "share_le_8": round(float((d[sel] <= 8).mean()), 4)}
    out = {
        "n_pairs_in_manifest": len(manifest),
        "n_answered_effective": len(rows),
        "n_unanswered": len(manifest) - len(answers),
        "n_uncertain": sum(1 for v in answers.values() if v is None),
        "threshold_curve": curve,
        "best_f1": best_f1,
        "best_balanced_accuracy": best_ba,
        "chosen_threshold_f1": best_f1.get("threshold"),
        "bin_positive_rates": bin_stats,
        "datasets": datasets,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: out[k] for k in ("n_answered_effective", "best_f1",
                                          "best_balanced_accuracy", "bin_positive_rates")},
                     ensure_ascii=False, indent=2))
    print("wrote", OUT)


if __name__ == "__main__":
    main()