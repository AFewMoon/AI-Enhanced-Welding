"""Fig.10 跨数据集泄漏审计矩阵（读 results/cross_audit.json，不重算）。"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, to_rgba
import numpy as np

HERE = Path(__file__).resolve().parent
RES = HERE.parent / "results"

# Shared paper palette (see paper/scripts/make_paper_figs.py).
C1 = "#A6355B"   # rgb(166, 53, 91)  - berry: leaky / emphasis
C2 = "#5BBBBC"   # rgb(91, 187, 188) - teal: clean / grouped
C3 = "#3B3338"   # rgb(59, 51, 56)   - charcoal: text, axes, neutral
C4 = "#FEF5D4"   # rgb(254, 245, 212) - cream: light fill
C5 = "#F3CFDC"   # rgb(243, 207, 220) - pink: light fill


def apply_palette_style() -> None:
    plt.rcParams.update({
        "text.color": C3,
        "axes.labelcolor": C3,
        "axes.edgecolor": C3,
        "axes.titlecolor": C3,
        "xtick.color": C3,
        "ytick.color": C3,
        "grid.color": C3,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
    })


def pct(x):
    return "—" if x is None else f"{x*100:.1f}%"


def main():
    c = json.loads((RES / "cross_audit.json").read_text(encoding="utf-8"))
    rows, labels, cells = [], [], []

    def add(row_label, exact, near8, group):
        labels.append(row_label)
        cells.append([exact, near8, group])
        rows.append(row_label)

    hf = c["hf-od"]
    ex = max(hf["exact"]["per_split"][s].get("share_matching_ref", 0) for s in ("valid", "test"))
    nr = max(hf["nearest_ref"][s]["shares"]["8"] for s in ("valid", "test"))
    gl = max(d["item_leak_rate"] for d in hf["group_leak"]["family_fine"]["splits"].values())
    add("HF-OD (det, n=2,028)", ex, nr, gl)

    rw = c["riawelc"]
    ex = max(rw["exact"]["per_split"][s].get("share_matching_ref", 0) for s in ("valid", "test"))
    nr = max(rw["nearest_ref"][s]["shares"]["8"] for s in ("valid", "test"))
    gl = max(d["item_leak_rate"] for d in rw["group_leak"]["radiograph"]["splits"].values())
    add("RIAWELC (cls, n=24,407)", ex, nr, gl)

    mw = c["maw"]
    g_off = max(mw["official"]["leak_to_train"][s]["item_leak_rate"] for s in ("valid", "test"))
    g_rand = max(mw["random_cycle_seed0"]["leak_to_train"][s]["item_leak_rate"] for s in ("valid", "test"))
    add("MAW official run-split", None, None, g_off)
    add("MAW random cycle split", None, None, g_rand)
    add("weld-surface (single split)", None, None, None)

    arr = np.array([[np.nan if v is None else v for v in r] for r in cells], dtype=float)
    apply_palette_style()
    # Sequential map built only from the paper palette:
    # low = cream -> light pink -> berry -> charcoal = high.
    cmap = LinearSegmentedColormap.from_list(
        "weld_palette_leakage",
        [(0.0, C4), (0.15, C5), (0.50, C1), (1.0, C3)],
    )
    cmap.set_bad(to_rgba(C3, 0.12))
    fig, ax = plt.subplots(figsize=(8.6, 4.2), dpi=200)
    im = ax.imshow(arr, cmap=cmap, vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(3))
    ax.set_xticklabels(["Exact duplicate\n(byte-identical in train)",
                        "Near-duplicate dHash<=8\n(linked to train)",
                        "Group / run leakage\n(main family, item-level)"], fontsize=9)
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(labels, fontsize=9)
    for i in range(arr.shape[0]):
        for j in range(arr.shape[1]):
            v = arr[i, j]
            txt = "N/A" if np.isnan(v) else f"{v*100:.1f}%"
            if np.isnan(v):
                col = C3
            else:
                rgb = cmap(float(v))[:3]
                lum = 0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2]
                col = "white" if lum < 0.45 else C3
            ax.text(j, i, txt, ha="center", va="center", fontsize=10, color=col, fontweight="bold")
    cb = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
    cb.set_label("leakage rate (max over non-train splits)", fontsize=8)
    cb.outline.set_edgecolor(C3)
    cb.ax.tick_params(color=C3, labelcolor=C3)
    ax.set_title("Cross-dataset split-leakage audit (leakbench, one protocol)", fontsize=11)
    for spine in ax.spines.values():
        spine.set_edgecolor(C3)
    fig.tight_layout()
    out = RES / "fig10_leakage_matrix.png"
    fig.savefig(out, bbox_inches="tight")
    print("wrote", out)


if __name__ == "__main__":
    main()