"""E6 真实数据剂量-反应：泄漏暴露量（测试集里与训练同组/重复/近重复的样本占比） vs 归一化虚高。

数据源：
  HF-OD   : detbench/results/deep.csv（official vs families，各 model 的 seed 均值；指标 defect_AP50）
            暴露量 = hf-od/audit.json 的 family_fine 最大图级泄漏（test 45.2%，同时记 near-dup / exact）
  RIAWELC : clsbench/results/probe.json（official vs radiograph-grouped 3-seed 均值；指标 accuracy）
            暴露量 = riawelc/audit.json 的 exact=100% / radiograph=100%
  MAW     : arcweld/results/protocol_matrix.json（B 随机 cycle 划分 vs repeated_run5 清洁基线；指标 macro-F1）
            暴露量 = maw/audit.json 的 B 协议 item_leak_rate=100%
  Δ% = (leaky − clean) / clean × 100；Δpp = leaky − clean（pp）
输出 results/dose_response.json + fig9_dose_response.png（Spearman 相关 + 散点）。
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
LEAK = HERE.parent / "results"
DET = ROOT / "experiments" / "detbench" / "results"
ARC = ROOT / "experiments" / "arcweld" / "results"
CLS = ROOT / "experiments" / "clsbench" / "results"


def spearman(x, y):
    rx = pd.Series(x).rank().to_numpy()
    ry = pd.Series(y).rank().to_numpy()
    rho = float(np.corrcoef(rx, ry)[0, 1])
    n = len(x)
    # 近似双侧 p（t 分布，df=n-2）
    if abs(rho) >= 1:
        return rho, 0.0
    t = rho * np.sqrt((n - 2) / (1 - rho ** 2))
    try:
        from scipy import stats
        p = float(2 * stats.t.sf(abs(t), df=n - 2))
    except Exception:
        p = float("nan")
    return rho, p


def main():
    pts = []
    # ---------------- HF-OD ----------------
    d = pd.read_csv(DET / "deep.csv")
    d["seed"] = d["seed"].astype(int)
    aud = json.loads((LEAK / "hf-od" / "audit.json").read_text(encoding="utf-8"))
    exp_fam = max(v["item_leak_rate"] for v in aud["groups"]["family_fine"]["splits"].values())
    exp_near = max(aud["near_duplicates"]["reference_nearest"][s]["shares"]["8"] for s in ("valid", "test"))
    exp_exact = max(aud["exact_duplicates"]["per_split"][s].get("share_matching_ref", 0) for s in ("valid", "test"))
    for m, g in d.groupby("model"):
        o = g[g.protocol == "official"]["defect_ap50"]
        f = g[g.protocol == "families"]["defect_ap50"]
        if len(o) == 0 or len(f) == 0:
            continue
        pts.append({
            "dataset": "HF-OD", "model": m, "metric": "AP50",
            "leaky_protocol": "official", "clean_protocol": "families",
            "leaky_score": round(float(o.mean()), 4), "leaky_sd": round(float(o.std(ddof=1)), 4) if len(o) > 1 else None,
            "leaky_n": int(len(o)),
            "clean_score": round(float(f.mean()), 4), "clean_sd": round(float(f.std(ddof=1)), 4) if len(f) > 1 else None,
            "clean_n": int(len(f)),
            "delta_pp": round(float(o.mean() - f.mean()) * 100, 2),
            "delta_pct": round((float(o.mean()) - float(f.mean())) / max(1e-9, float(f.mean())) * 100, 1),
            "exposure_group": round(exp_fam, 4), "exposure_near_dup": round(exp_near, 4),
            "exposure_exact": round(exp_exact, 4), "complete": bool(len(o) >= 5 and len(f) >= 5),
        })

    # ---------------- RIAWELC ----------------
    pr = json.loads((CLS / "probe.json").read_text(encoding="utf-8"))
    rw = json.loads((LEAK / "riawelc" / "audit.json").read_text(encoding="utf-8"))
    off = pr["protocols"]["official"]["test"]
    rg = pr["protocols"]["radiograph_grouped5"]["summary"]["pooled_oof"]
    exp_exact_r = max(v.get("share_matching_ref", 0) for v in rw["exact_duplicates"]["per_split"].values())
    exp_fam_r = max(v["item_leak_rate"] for v in rw["groups"]["radiograph"]["splits"].values())
    for metric, key in (("accuracy", "accuracy"), ("macro_f1", "macro_f1")):
        pts.append({
            "dataset": "RIAWELC", "model": "ResNet18-frozen+LR", "metric": key,
            "leaky_protocol": "official", "clean_protocol": "radiograph_grouped5",
            "leaky_score": off[key], "leaky_sd": None, "leaky_n": 1,
            "clean_score": rg[key]["mean"], "clean_sd": rg[key]["std"], "clean_n": 3,
            "delta_pp": round((off[key] - rg[key]["mean"]) * 100, 2),
            "delta_pct": round((off[key] - rg[key]["mean"]) / max(1e-9, rg[key]["mean"]) * 100, 1),
            "exposure_group": round(exp_fam_r, 4), "exposure_near_dup": 1.0,
            "exposure_exact": round(exp_exact_r, 4), "complete": True,
        })

    # ---------------- MAW ----------------
    pm = json.loads((ARC / "protocol_matrix.json").read_text(encoding="utf-8"))
    mw = json.loads((LEAK / "maw" / "audit.json").read_text(encoding="utf-8"))
    exp_b = max(v["item_leak_rate"] for v in mw["protocols"]["B_random_cycle_split_seed0"]["leak_to_train"].values())
    for m in pm["models"]:
        mm = pm["matrix"][m]
        if "B_random_cycle" in mm and "repeated_run5" in mm:
            b = mm["B_random_cycle"]["macro_f1"]
            c = mm["repeated_run5"]["macro_f1"]; csd = mm["repeated_run5"].get("macro_f1_std", 0)
            pts.append({
                "dataset": "MAW", "model": m, "metric": "macro_f1",
                "leaky_protocol": "B_random_cycle", "clean_protocol": "repeated_run5",
                "leaky_score": b, "leaky_sd": None, "leaky_n": 1,
                "clean_score": c, "clean_sd": csd, "clean_n": 5,
                "delta_pp": round((b - c) * 100, 2),
                "delta_pct": round((b - c) / max(1e-9, c) * 100, 1),
                "exposure_group": round(exp_b, 4), "exposure_near_dup": None,
                "exposure_exact": None, "complete": True,
            })

    valid = [p for p in pts if p.get("complete")]
    for p in pts:
        # 天花板校正：泄漏填补了 clean 基线与 100 分之间多少 "剩余空间"；
        # 用未舍入的 leaky/clean 原始分计算，避免 delta_pp 的显示舍入被二次放大
        raw_delta_pp = (p["leaky_score"] - p["clean_score"]) * 100.0
        p["headroom_recovery_pct"] = round(raw_delta_pp / max(1e-9, 100.0 - p["clean_score"] * 100.0) * 100.0, 1)
    xs = [p["exposure_group"] for p in valid]
    ys = [p["delta_pct"] for p in valid]
    ys2 = [p["headroom_recovery_pct"] for p in valid]
    rho, pval = spearman(xs, ys) if len(valid) >= 3 else (None, None)
    rho2, pval2 = spearman(xs, ys2) if len(valid) >= 3 else (None, None)
    out = {
        "description": "Real-data leakage exposure vs normalized inflation: Δ% = (leaky − clean)/clean×100, and ceiling-corrected headroom recovery = (leaky − clean)/(100 − clean)×100. All derived quantities are computed from unrounded scores.",
        "exposure_definition": "share of evaluation items sharing the main group with train in the leaky protocol",
        "spearman_delta_pct": {"rho": None if rho is None else round(rho, 3),
                               "p_approx": None if pval is None or np.isnan(pval) else round(pval, 4),
                               "n_points": len(valid)},
        "spearman_headroom_recovery": {"rho": None if rho2 is None else round(rho2, 3),
                                       "p_approx": None if pval2 is None or np.isnan(pval2) else round(pval2, 4),
                                       "n_points": len(valid)},
        "spearman": {"rho": None if rho2 is None else round(rho2, 3),
                     "p_approx": None if pval2 is None or np.isnan(pval2) else round(pval2, 4),
                     "n_points": len(valid),
                     "note": "primary = headroom-corrected (ceiling-aware) correlation"},
        "caveats": [
            "各数据集指标不同（HF AP50 / RIAWELC accuracy、macro-F1 / MAW macro-F1），Δ% 做尺度归一后跨任务比较。",
            "RIAWELC 清洁基线已达 ~89% accuracy，存在天花板压缩；其原始 Δpp 与 HF 同量级（+9.3pp vs +12.3~21.1pp）。",
            "MAW 的清洁基线取 5 次替代 run 级划分均值（单次官方 A 本身偏高 +0.020~+0.149，未计入虚高）。",
            "真实数据为观察性关联（n 小，且同数据集点不独立）；因果结论需干预实验或合成沙盘，后者为可选扩展，尚未开展。",
        ],
        "points": pts,
    }
    (LEAK / "dose_response.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("wrote", LEAK / "dose_response.json", "valid points:", len(valid), "spearman:", out["spearman"])

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    colors = {"HF-OD": "#1f77b4", "RIAWELC": "#d62728", "MAW": "#2ca02c"}
    fig, axes = plt.subplots(1, 2, figsize=(12.4, 4.6), dpi=200, sharex=True)
    for ax, key, ylab, sp in (
        (axes[0], "delta_pct", "relative inflation Δ% = (leaky − clean) / clean × 100",
         out["spearman_delta_pct"]),
        (axes[1], "headroom_recovery_pct", "ceiling-corrected headroom recovery = Δpp / (100 − clean) × 100",
         out["spearman_headroom_recovery"]),
    ):
        for ds in ("HF-OD", "RIAWELC", "MAW"):
            sub = [p for p in valid if p["dataset"] == ds]
            if not sub:
                continue
            ax.scatter([p["exposure_group"] for p in sub], [p[key] for p in sub],
                       s=46, color=colors[ds], label=ds, alpha=0.85, edgecolor="white")
            for p in sub:
                ax.annotate(p["model"] if ds != "RIAWELC" else p["metric"], (p["exposure_group"], p[key]),
                            fontsize=6.5, xytext=(4, 3), textcoords="offset points")
        ax.axhline(0, color="gray", lw=0.8, ls="--")
        ax.set_xlabel("leakage exposure: share of eval items sharing main group with train")
        ax.set_ylabel(ylab)
        ax.set_title("Spearman ρ=%.2f (n=%d, p≈%.2f)" % (sp["rho"] if sp["rho"] is not None else float("nan"), len(valid),
                                                         sp["p_approx"] if sp["p_approx"] is not None else float("nan")),
                     fontsize=9)
        ax.set_xlim(-0.03, 1.05)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8, loc="upper left")
    suffix = "" if all(p.get("complete") for p in pts) else " (provisional while E3 seeds still running)"
    fig.suptitle("E6 — real-data dose–response" + suffix, fontsize=10)
    fig.tight_layout()
    fig.savefig(LEAK / "fig9_dose_response.png", bbox_inches="tight")
    print("wrote", LEAK / "fig9_dose_response.png")


if __name__ == "__main__":
    main()