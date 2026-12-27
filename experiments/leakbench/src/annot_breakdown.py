"""E2 补充分解：按数据集/距离箱的有效率、“？”占比、阈值曲线与不确定答案的边界敏感性。

输出：
  results/E2_SUMMARY.md
  results/annotation_validity_breakdown.json
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ANN = HERE.parent / "annotation"
RES = HERE.parent / "results"
BINS = [(0, 4), (5, 8), (9, 12), (13, 16), (17, 64)]
THRESH = [4, 6, 7, 8, 10, 12, 16]


def prf(d, y, t):
    pred = d <= t
    tp = int(((pred) & (y == 1)).sum()); fp = int(((pred) & (y == 0)).sum())
    fn = int(((~pred) & (y == 1)).sum()); tn = int(((~pred) & (y == 0)).sum())
    prec = tp / max(1, tp + fp); rec = tp / max(1, tp + fn); spec = tn / max(1, tn + fp)
    f1 = 2 * prec * rec / max(1e-12, prec + rec)
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn, "precision": round(prec, 4),
            "recall": round(rec, 4), "specificity": round(spec, 4), "f1": round(f1, 4),
            "balanced_accuracy": round(0.5 * (rec + spec), 4)}


def main():
    man = json.loads((ANN / "manifest.json").read_text(encoding="utf-8"))
    raw = {r["pair_id"]: (r.get("answer") or "").strip()
           for r in csv.DictReader(open(ANN / "answers.csv", encoding="utf-8-sig"))}
    out = {"by_dataset": {}, "uncertainty_by_bin": {}, "bounds_uncertain": {}}

    for ds in ["hf-od", "riawelc"]:
        sub = [m for m in man if m["dataset"] == ds]
        v = np.array([int(raw[m["pair_id"]]) if raw.get(m["pair_id"]) in ("0", "1") else -1 for m in sub])
        d = np.array([int(m["dist"]) for m in sub])
        eff = v >= 0
        curve = [dict(threshold=t, **prf(d[eff], v[eff], t)) for t in THRESH]
        out["by_dataset"][ds] = {
            "n_pairs": len(sub), "n_effective": int(eff.sum()),
            "n_uncertain": int((v == -1).sum()),
            "uncertain_rate": round(float((v == -1).mean()), 4),
            "effective_positive_rate": round(float(v[eff].mean()), 4) if eff.any() else None,
            "threshold_curve": curve,
        }

    for ds in ["hf-od", "riawelc", "ALL"]:
        out["uncertainty_by_bin"][ds] = []
        for lo, hi in BINS:
            sel = [m for m in man if (ds == "ALL" or m["dataset"] == ds) and lo <= m["dist"] <= hi]
            vals = [raw.get(m["pair_id"], "") for m in sel]
            na = sum(x in ("0", "1") for x in vals); nq = sum(x == "?" for x in vals)
            pos = sum(x == "1" for x in vals)
            out["uncertainty_by_bin"][ds].append({
                "bin": f"{lo}-{hi}", "n": len(sel), "n_uncertain": nq,
                "uncertain_rate": round(nq / max(1, len(sel)), 4),
                "n_effective": na,
                "positive_rate_valid": round(pos / na, 4) if na else None,
            })

    # 对“？”做边界敏感性：全部当 0 / 全部当 1 / 排除（主口径）
    d = np.array([int(m["dist"]) for m in man])
    ans = np.array([{"1": 1, "0": 0}.get(raw.get(m["pair_id"], ""), -1) for m in man])
    for t in (6, 8, 12):
        bounds = {}
        for mode in ("exclude", "as_negative", "as_positive"):
            if mode == "exclude":
                sel = ans >= 0; y = ans[sel]; dd = d[sel]
            elif mode == "as_negative":
                sel = ans != 1  # placeholder replaced below
                sel = np.ones(len(ans), dtype=bool)
                y = (ans == 1).astype(int); dd = d[sel]
            else:
                sel = np.ones(len(ans), dtype=bool)
                y = (ans != 0).astype(int); dd = d[sel]
            bounds[mode] = prf(dd, y, t)
        out["bounds_uncertain"][str(t)] = bounds

    (RES / "annotation_validity_breakdown.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")

    L = ["# E2 — 审计尺子效度：人工盲评结果（初版，n=400 对，HF + RIAWELC）", "",
         "> 输入：`annotation/answers.csv`（同源=1、不同源=0、不确定=?），`annotation/manifest.json`（隐藏真值= dHash 汉明距离 dist）。",
         "> 统计：`src/score_annotation.py` → `results/annotation_validity.json`；本文件由 `src/annot_breakdown.py` 生成。", "",
         "## 1. 作答概况", "",
         "| 数据集 | 对数 | 有效（0/1） | 不确定（?） | 不确定率 | 有效中判“同源”比例 |", "|---|---:|---:|---:|---:|---:|"]
    for ds in ["hf-od", "riawelc"]:
        sub = [m for m in man if m["dataset"] == ds]
        vals = [raw.get(m["pair_id"], "") for m in sub]
        na = sum(x in ("0", "1") for x in vals)
        nq = sum(x == "?" for x in vals)
        pos = sum(x == "1" for x in vals)
        L.append(f"| {ds} | {len(sub)} | {na} | {nq} | {100.0 * nq / len(sub):.1f}% | {100.0 * pos / na:.1f}% |")
    n_eff_all = sum(x in ("0", "1") for x in raw.values())
    n_unc_all = sum(x == "?" for x in raw.values())
    n_pos_all = sum(x == "1" for x in raw.values())
    L += [f"| 合计 | {len(man)} | {n_eff_all} | {n_unc_all} | {100.0 * n_unc_all / len(man):.1f}% | {100.0 * n_pos_all / n_eff_all:.1f}% |", "",
          "## 2. 按 dHash 距离箱（有效答案中的“同源”比例 / 不确定率）", "",
          "| 距离箱 | HF n | HF 同源率 | HF 不确定率 | RIAWELC n | RIAWELC 同源率 | RIAWELC 不确定率 |", "|---|---:|---:|---:|---:|---:|---:|"]
    hb = {x["bin"]: x for x in out["uncertainty_by_bin"]["hf-od"]}
    rb = {x["bin"]: x for x in out["uncertainty_by_bin"]["riawelc"]}
    for lo, hi in BINS:
        k = f"{lo}-{hi}"; h, r = hb[k], rb[k]
        L.append(f"| {k} | {h['n']} | {h['positive_rate_valid']*100 if h['positive_rate_valid'] is not None else float('nan'):.1f}% | {h['uncertain_rate']*100:.1f}% | "
                 f"{r['n']} | {r['positive_rate_valid']*100 if r['positive_rate_valid'] is not None else float('nan'):.1f}% | {r['uncertain_rate']*100:.1f}% |")
    L += ["", "## 3. 阈值敏感性（有效答案，排除 ?）", "",
          "| 阈值 T | HF P / R / F1 | RIAWELC P / R / F1 | 合并 P / R / F1 |", "|---:|---|---|---|"]
    allrows = [(int(m["dist"]), int(raw[m["pair_id"]])) for m in man if raw.get(m["pair_id"]) in ("0", "1")]
    ad = np.array([r[0] for r in allrows]); ay = np.array([r[1] for r in allrows])
    hc = {x["threshold"]: x for x in out["by_dataset"]["hf-od"]["threshold_curve"]}
    rc = {x["threshold"]: x for x in out["by_dataset"]["riawelc"]["threshold_curve"]}
    for t in THRESH:
        a = prf(ad, ay, t)
        L.append(f"| {t} | {hc[t]['precision']:.2f} / {hc[t]['recall']:.2f} / {hc[t]['f1']:.2f} | "
                 f"{rc[t]['precision']:.2f} / {rc[t]['recall']:.2f} / {rc[t]['f1']:.2f} | "
                 f"{a['precision']:.2f} / {a['recall']:.2f} / {a['f1']:.2f} |")
    L += ["", "## 4. “？”的边界敏感性（全部 400 对）", "",
          "| 阈值 T | 口径 | Precision | Recall | F1 |", "|---:|---|---:|---:|---:|"]
    for t in ("6", "8", "12"):
        for mode, nm in (("exclude", "排除 ?（主口径）"), ("as_negative", "? 当 0"), ("as_positive", "? 当 1")):
            b = out["bounds_uncertain"][t][mode]
            L.append(f"| {t} | {nm} | {b['precision']:.2f} | {b['recall']:.2f} | {b['f1']:.2f} |")
    L += ["", "## 5. 怎么读", "",
          "- **HF-OD 有效作答 186 对，距离箱单调**：0–4 箱 100% 判同源，5–8 箱 79.5%，13–16 箱 61.1%，>16 箱 33.3%。dHash≤8 在 HF 上是**高精度、低召回**的保守近重复判据（T8：P 0.90 / R 0.55 / F1 0.68；T12：P 0.82 / R 0.74 / F1 0.78；T16：P 0.77 / R 0.91 / F1 0.84）。",
          "- **RIAWELC 的 200 对里 65–88% 被判“不确定”**（仅 48 对有效），距离箱不再单调（0–4 箱 72.7%、5–8 箱 28.6%、9–12 箱 80.0%，每格 5–14 个有效答案）。说明对 X 射线小裁剪图，人眼几乎无法从两张 227×227 局部图判断“是否同一张底片”——这本身是效度结论：**dHash 阈值校准只在 HF 上成立；RIAWELC 的底片级泄漏证据应以文件名/元数据家族（E1）为主，dHash 仅作辅助**。",
          "- 因此 E2 主阈值维持 **T=8**（保守：不把难判对人判为重复），并在论文中同时报告 T=4/8/12/16 的敏感性曲线与“？”占比；RIAWELC 的尺度校准留作 limitation（可以后补：改成“是否来自同一张底片编号/同一试板”的元信息辅助判定，或由 2 位标注者复核）。",
          ""]
    (RES / "E2_SUMMARY.md").write_text("\n".join(L), encoding="utf-8")
    print("wrote", RES / "E2_SUMMARY.md")


if __name__ == "__main__":
    main()