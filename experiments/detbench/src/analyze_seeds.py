"""E3：detbench 多种子反事实汇总（读 results/deep.csv）。

输出：
  results/seed_summary.json
  results/E3_SEED_SUMMARY.md
  results/fig_det_forest.png  （每个模型：逐 seed ΔAP 点 + 均值）
  results/fig_det_rankflip.png（official vs families 排名斜率图，按 seed 平均）
"""
from __future__ import annotations

import json
from collections import defaultdict
from itertools import combinations
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import kendalltau

import common as C

RESULTS = C.RESULTS
MODELS_ORDER = ["yolo11n", "yolov8n", "yolo11s", "yolov8s"]


def _f(v):
    return float(v) if v not in ("", None) else float("nan")


def load_rows():
    rows = C.read_csv(RESULTS / "deep.csv")
    out = []
    for r in rows:
        r = dict(r)
        r["seed"] = int(float(r.get("seed", 0) or 0))
        r["epochs"] = int(float(r.get("epochs", 0) or 0))
        for k in ("test_map50", "defect_ap50", "test_map50_95", "defect_ap50_95",
                  "val_map50", "precision", "recall", "f1"):
            if k in r:
                r[k] = _f(r[k])
        out.append(r)
    return out


def main() -> None:
    rows = load_rows()
    by_pm = defaultdict(list)
    for r in rows:
        by_pm[(r["protocol"], r["model"])].append(r)
    models = [m for m in MODELS_ORDER if any(k[1] == m for k in by_pm)]

    def stats(vals):
        vals = np.array(vals, dtype=float)
        return {"n": int(len(vals)), "mean": round(float(vals.mean()), 4),
                "sd": round(float(vals.std(ddof=1)), 4) if len(vals) > 1 else 0.0,
                "min": round(float(vals.min()), 4), "max": round(float(vals.max()), 4)}

    summary = {"protocols": {}, "delta": {}, "rank_flip": {}, "notes": {
        "seed0": "原始 run（训练 seed C.SEED=20261209）",
        "seeds_1_to_4": "字面种子 1..4",
        "primary_metric": "defect_ap50 (test)",
    }}
    for proto in ("official", "families", "random_item"):
        if not any(k[0] == proto for k in by_pm):
            continue
        summary["protocols"][proto] = {}
        for m in models:
            rs = sorted(by_pm.get((proto, m), []), key=lambda x: x["seed"])
            if not rs:
                continue
            summary["protocols"][proto][m] = {
                "seeds": [r["seed"] for r in rs],
                "defect_ap50": [round(r["defect_ap50"], 4) for r in rs],
                "test_map50": [round(r["test_map50"], 4) for r in rs],
                "test_map50_95": [round(r["test_map50_95"], 4) for r in rs],
                "stats_defect_ap50": stats([r["defect_ap50"] for r in rs]),
                "stats_test_map50": stats([r["test_map50"] for r in rs]),
                "seconds_total_mean": round(float(np.mean([float(r["seconds_total"]) for r in rs])), 1),
            }
    # paired delta official - families
    summary["delta"]["official_minus_families"] = {}
    deltas = {}
    for m in models:
        off = {r["seed"]: r for r in by_pm.get(("official", m), [])}
        fam = {r["seed"]: r for r in by_pm.get(("families", m), [])}
        seeds = sorted(set(off) & set(fam))
        if not seeds:
            continue
        d = [off[s]["defect_ap50"] - fam[s]["defect_ap50"] for s in seeds]
        rel = [(off[s]["defect_ap50"] - fam[s]["defect_ap50"]) / fam[s]["defect_ap50"] * 100
               for s in seeds if fam[s]["defect_ap50"] > 0]
        deltas[m] = {"seeds": seeds, "delta": d}
        summary["delta"]["official_minus_families"][m] = {
            "seeds": seeds,
            "per_seed_delta_ap50": [round(x, 4) for x in d],
            "mean": round(float(np.mean(d)), 4),
            "sd": round(float(np.std(d, ddof=1)), 4) if len(d) > 1 else 0.0,
            "min": round(float(np.min(d)), 4), "max": round(float(np.max(d)), 4),
            "rel_inflation_pct_per_seed": [round(x, 1) for x in rel],
            "rel_inflation_pct_mean": round(float(np.mean(rel)), 1) if rel else None,
            "n_positive": int(sum(1 for x in d if x > 0)),
        }
    # random_item - official (should be ~0 if random split is as leaky as official)
    if any(k[0] == "random_item" for k in by_pm):
        summary["delta"]["random_item_minus_official"] = {}
        for m in models:
            off = {r["seed"]: r for r in by_pm.get(("official", m), [])}
            rnd = {r["seed"]: r for r in by_pm.get(("random_item", m), [])}
            seeds = sorted(set(off) & set(rnd))
            if not seeds:
                continue
            d = [rnd[s]["defect_ap50"] - off[s]["defect_ap50"] for s in seeds]
            summary["delta"]["random_item_minus_official"][m] = {
                "seeds": seeds, "per_seed_delta_ap50": [round(x, 4) for x in d],
                "mean": round(float(np.mean(d)), 4)}

    # rank agreement per seed between protocols (on defect_ap50)
    def ranks(proto, seed, metric="defect_ap50"):
        vals = {}
        for m in models:
            rs = [r for r in by_pm.get((proto, m), []) if r["seed"] == seed]
            if rs:
                vals[m] = rs[0][metric]
        return vals

    def compare(proto_a, proto_b):
        seeds = sorted({s for k in by_pm if k[0] == proto_a
                        for s in [r["seed"] for r in by_pm[k]]} &
                       {s for k in by_pm if k[0] == proto_b
                        for s in [r["seed"] for r in by_pm[k]]})
        out = {"per_seed": [], "pair_flip_counts": defaultdict(int), "tau": []}
        for s in seeds:
            a, b = ranks(proto_a, s), ranks(proto_b, s)
            common = sorted(set(a) & set(b))
            if len(common) < 2:
                continue
            va, vb = [a[m] for m in common], [b[m] for m in common]
            order_a = sorted(common, key=lambda m: -a[m])
            order_b = sorted(common, key=lambda m: -b[m])
            tau = kendalltau(va, vb).statistic
            out["tau"].append(round(float(tau), 3))
            flips = []
            for x, y in combinations(common, 2):
                same = (a[x] - a[y]) * (b[x] - b[y]) > 0
                if not same:
                    flips.append(f"{x}/{y}")
                    out["pair_flip_counts"][f"{x}/{y}"] += 1
            out["per_seed"].append({"seed": s, "order_a": order_a, "order_b": order_b,
                                    "tau": round(float(tau), 3), "flipped_pairs": flips})
        out["pair_flip_counts"] = dict(out["pair_flip_counts"])
        return out

    summary["rank_flip"]["official_vs_families"] = compare("official", "families")
    if any(k[0] == "random_item" for k in by_pm):
        summary["rank_flip"]["official_vs_random_item"] = compare("official", "random_item")

    (RESULTS / "seed_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2),
                                               encoding="utf-8")

    # markdown
    lines = ["# E3 detbench 多种子汇总", "",
             "| 模型 | 协议 | n seeds | defect_AP50 mean±sd | test_mAP50 mean±sd |", "|---|---|---:|---|---|"]
    for proto in ("official", "families", "random_item"):
        for m in models:
            st = summary["protocols"].get(proto, {}).get(m)
            if not st:
                continue
            a, b = st["stats_defect_ap50"], st["stats_test_map50"]
            lines.append(f"| {m} | {proto} | {a['n']} | {a['mean']:.4f} ± {a['sd']:.4f} | "
                         f"{b['mean']:.4f} ± {b['sd']:.4f} |")
    lines += ["", "## Δ (official − families), defect_AP50 逐 seed", "",
              "| 模型 | seeds | 逐 seed Δ | mean±sd | min–max | 相对虚高 | Δ>0 次数 |", "|---|---|---|---|---|---|---|"]
    for m in models:
        d = summary["delta"]["official_minus_families"].get(m)
        if not d:
            continue
        lines.append(f"| {m} | {d['seeds']} | {d['per_seed_delta_ap50']} | "
                     f"{d['mean']:.4f} ± {d['sd']:.4f} | {d['min']:.4f}–{d['max']:.4f} | "
                     f"{d['rel_inflation_pct_mean']}% | {d['n_positive']}/{len(d['seeds'])} |")
    rf = summary["rank_flip"]["official_vs_families"]
    lines += ["", f"排序一致性（official vs families）：Kendall τ per seed = {rf['tau']}；"
                  f"翻转对次数 = {rf['pair_flip_counts']}"]
    (RESULTS / "E3_SEED_SUMMARY.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # figures
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    ypos = np.arange(len(models))[::-1]
    for y, m in zip(ypos, models):
        d = summary["delta"]["official_minus_families"].get(m)
        if not d:
            continue
        xs = d["per_seed_delta_ap50"]
        jitter = np.linspace(-0.12, 0.12, len(xs))
        ax.scatter(xs, np.full(len(xs), y) + jitter, s=26, color="#1f77b4", alpha=0.8,
                   label="per-seed Δ" if m == models[0] else None)
        ax.scatter([d["mean"]], [y], marker="D", s=64, color="#d62728", zorder=3,
                   label="mean Δ" if m == models[0] else None)
    ax.axvline(0, color="#888", lw=1, ls="--")
    ax.set_yticks(ypos)
    ax.set_yticklabels(models)
    ax.set_xlabel("Δ defect_AP50 (official − families)")
    ax.set_title("HF weld-defect detection: leakage inflation across seeds")
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(RESULTS / "fig_det_forest.png", dpi=160)
    plt.close(fig)

    # rank slope plot using mean values
    fig, ax = plt.subplots(figsize=(4.8, 3.6))
    for m in models:
        a = summary["protocols"]["official"][m]["stats_defect_ap50"]["mean"]
        b = summary["protocols"]["families"][m]["stats_defect_ap50"]["mean"]
        ax.plot([0, 1], [a, b], marker="o", label=m)
        ax.text(-0.04, a, f"{m} {a:.2f}", ha="right", va="center", fontsize=7)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["official", "families (clean)"])
    ax.set_xlim(-0.35, 1.05)
    ax.set_ylabel("defect_AP50 (mean over seeds)")
    ax.set_title("Leaderboard re-ordering")
    fig.tight_layout()
    fig.savefig(RESULTS / "fig_det_rankflip.png", dpi=160)
    plt.close(fig)
    print("wrote", RESULTS / "seed_summary.json")
    print("\n".join(lines[:30]))


if __name__ == "__main__":
    main()