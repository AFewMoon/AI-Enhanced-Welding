"""E5 汇总：把 baseline.json / deep.json / protocol_matrix_cpu.json / protocol_matrix_deep.json
汇成一张协议矩阵，并计算排序翻转（Kendall τ）。输出 results/protocol_matrix.json + fig8_protocol_forest.png。
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import loader  # noqa: E402

RESULTS = Path(loader.ROOT) / "experiments" / "arcweld" / "results"
LABEL = {"logreg": "LogReg", "hist_gbdt": "HistGBDT", "cnn_1d": "CNN-1D",
         "tcn": "TCN", "transformer": "Transformer", "resnet1d": "ResNet-1D"}
ORDER = ["logreg", "hist_gbdt", "cnn_1d", "tcn", "transformer", "resnet1d"]


def load(name):
    p = RESULTS / name
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def kendall_tau(a: dict, b: dict):
    """a, b: model -> score（模型集合取交集）。返回 τ 与翻转对数（总对数）。"""
    ms = [m for m in ORDER if m in a and m in b]
    conc = disc = 0
    flips = []
    for i in range(len(ms)):
        for j in range(i + 1, len(ms)):
            x, y = ms[i], ms[j]
            sa = np.sign(a[x] - a[y])
            sb = np.sign(b[x] - b[y])
            if sa * sb > 0:
                conc += 1
            elif sa * sb < 0:
                disc += 1
                flips.append([x, y])
    n = conc + disc
    tau = (conc - disc) / n if n else None
    return {"n_models": len(ms), "n_pairs": n, "concordant": conc, "discordant": disc,
            "kendall_tau": None if tau is None else round(float(tau), 3), "flipped_pairs": flips}


def main():
    base = load("baseline.json") or {}
    deep = load("deep.json") or {}
    cpu = load("protocol_matrix_cpu.json") or {}
    dd = load("protocol_matrix_deep.json") or {}

    matrix = {m: {} for m in ORDER}
    # A：官方 run 划分（单次）
    for m in ORDER:
        if m in base.get("protocols", {}).get("A_official_run_split", {}).get("models", {}):
            v = base["protocols"]["A_official_run_split"]["models"][m]["test"]
            matrix[m]["A_official"] = {"macro_f1": v["macro_f1"],
                                       "balanced_accuracy": v["balanced_accuracy"],
                                       "n_splits": 1, "note": "single official run split; baseline.json"}
        elif m in deep.get("protocol_a", {}).get("models", {}):
            v = deep["protocol_a"]["models"][m]["test"]
            matrix[m]["A_official"] = {"macro_f1": v["macro_f1"],
                                       "balanced_accuracy": v["balanced_accuracy"],
                                       "n_splits": 1, "note": "single official run split; deep.json"}
    # CV run-level 5-fold
    cvsrc = {}
    for m, v in deep.get("run_cv", {}).get("summary", {}).items():
        cvsrc[m] = v
    for m, v in cpu.get("cv_run5", {}).get("summary", {}).items():
        cvsrc.setdefault(m, v)
    for m, v in cvsrc.items():
        matrix[m]["run_cv5"] = {"macro_f1": v["macro_f1_mean"], "macro_f1_std": v["macro_f1_std"],
                                "balanced_accuracy": v["balanced_accuracy_mean"],
                                "n_splits": v["folds"], "leak": 0.0}
    # 重复 run 级划分（5 次，1 seed/划分）
    for m, v in cpu.get("repeat_run_splits", {}).get("summary", {}).items():
        matrix[m]["repeated_run5"] = {"macro_f1": v["macro_f1_mean"], "macro_f1_std": v["macro_f1_std"],
                                      "macro_f1_min": v["macro_f1_min"], "macro_f1_max": v["macro_f1_max"],
                                      "balanced_accuracy": v["balanced_accuracy_mean"],
                                      "n_splits": v["n_splits"], "leak": 0.0}
    for m, v in dd.get("repeated_run_splits", {}).get("summary", {}).items():
        matrix[m]["repeated_run5"] = {"macro_f1": v["macro_f1_mean"], "macro_f1_std": v["macro_f1_std"],
                                      "balanced_accuracy": v["balanced_accuracy_mean"],
                                      "n_splits": v["n_splits"], "leak": 0.0}
    # B：随机 cycle 划分（泄漏）
    for m in ORDER:
        if m in base.get("protocols", {}).get("B_random_cycle_split", {}).get("models", {}):
            v = base["protocols"]["B_random_cycle_split"]["models"][m]["test"]
            matrix[m]["B_random_cycle"] = {"macro_f1": v["macro_f1"],
                                           "balanced_accuracy": v["balanced_accuracy"],
                                           "n_splits": 1, "leak": 1.0, "note": "baseline.json"}
    for m, v in dd.get("protocol_b", {}).get("models", {}).items():
        matrix[m]["B_random_cycle"] = {"macro_f1": v["test"]["macro_f1"],
                                       "macro_f1_std": v["test"]["macro_f1_std"],
                                       "balanced_accuracy": v["test"]["balanced_accuracy"],
                                       "n_splits": len(v.get("seeds", [])), "leak": 1.0}

    # 排序翻转
    flips = {}
    rank_blk = {}
    for proto in ("A_official", "run_cv5", "repeated_run5", "B_random_cycle"):
        sc = {m: matrix[m][proto]["macro_f1"] for m in ORDER if proto in matrix[m]}
        rank_blk[proto] = {"scores": sc,
                           "ranking": sorted(sc, key=lambda m: -sc[m])}
    if rank_blk["A_official"]["scores"] and rank_blk["repeated_run5"]["scores"]:
        flips["A_vs_repeated_run5"] = kendall_tau(rank_blk["A_official"]["scores"],
                                                  rank_blk["repeated_run5"]["scores"])
    if rank_blk["A_official"]["scores"] and rank_blk["run_cv5"]["scores"]:
        flips["A_vs_run_cv5"] = kendall_tau(rank_blk["A_official"]["scores"],
                                            rank_blk["run_cv5"]["scores"])
    if rank_blk["A_official"]["scores"] and rank_blk["B_random_cycle"]["scores"]:
        flips["A_vs_B_random_cycle"] = kendall_tau(rank_blk["A_official"]["scores"],
                                                   rank_blk["B_random_cycle"]["scores"])
    out = {"dataset": "metal-arc-welding", "models": ORDER, "matrix": matrix,
           "rankings": rank_blk, "rank_flips": flips,
           "notes": [
               "A_official：官方单一 run 级划分（52/8/8 run）；deep 模型 5 seeds 平均，logreg/HGB 单次拟合。",
               "run_cv5：5 折 run-level CV（与 deep.py 相同折）；每折 1 seed。",
               "repeated_run5：5 次替代 run 级划分（seed 100–104，8/8 run 划分，与官方同规模、run 泄漏=0）；每划分 1 seed。",
               "B_random_cycle：随机 cycle 80/10/10（seed 0），测试 cycle 的 run 100% 在 train 中出现（见 leakbench/results/maw/audit.json）。",
           ]}
    p = RESULTS / "protocol_matrix.json"
    p.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("wrote", p)
    print(json.dumps(flips, ensure_ascii=False, indent=2))

    # 图：forest
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(9.2, 5.2), dpi=200)
    colors = {"A_official": "#1f77b4", "run_cv5": "#2ca02c", "repeated_run5": "#ff7f0e",
              "B_random_cycle": "#d62728"}
    names = {"A_official": "A: official run split (single)", "run_cv5": "5-fold run-level CV",
             "repeated_run5": "5 repeated run splits (mean±sd)", "B_random_cycle": "B: random cycle split (100% run leak)"}
    ys = np.arange(len(ORDER))[::-1]
    for k, proto in enumerate(["run_cv5", "repeated_run5", "A_official", "B_random_cycle"]):
        xs, es, yy = [], [], []
        for i, m in enumerate(ORDER):
            if proto in matrix[m]:
                xs.append(matrix[m][proto]["macro_f1"]); es.append(matrix[m][proto].get("macro_f1_std", 0)); yy.append(ys[i])
        off = (k - 1.5) * 0.14
        if xs:
            ax.errorbar(xs, np.array(yy) + off, xerr=es, fmt="o", capsize=3, ms=6,
                        color=colors[proto], label=names[proto])
    ax.set_yticks(ys); ax.set_yticklabels([LABEL[m] for m in ORDER])
    ax.set_xlabel("test macro-F1 (higher = better)")
    ax.set_title("E5 — Metal Arc Welding: protocol matrix across models")
    ax.grid(axis="x", alpha=0.3)
    ax.legend(fontsize=7, loc="lower right")
    fig.tight_layout()
    fig.savefig(RESULTS / "fig8_protocol_forest.png", bbox_inches="tight")
    print("wrote", RESULTS / "fig8_protocol_forest.png")


if __name__ == "__main__":
    main()