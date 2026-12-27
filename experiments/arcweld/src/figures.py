"""Figures for the Metal Arc Welding baseline results.

fig3: protocol A (official run-level split) vs protocol B (random cycle split)
fig4: confusion matrices of the best protocol-A model under both protocols
"""

import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import loader  # noqa: E402

RES = os.path.join(loader.ROOT, "experiments", "arcweld", "results")
FIG = os.path.join(loader.ROOT, "experiments", "arcweld", "figures")

MODELS = [("majority", "majority"), ("logreg", "logistic reg."),
          ("hist_gbdt", "hist. GBDT"), ("cnn_1d", "1-D CNN")]


def main():
    with open(os.path.join(RES, "baseline.json"), encoding="utf-8") as fh:
        res = json.load(fh)
    protos = res["protocols"]
    a = protos["A_official_run_split"]["models"]
    b = protos["B_random_cycle_split"]["models"]

    os.makedirs(FIG, exist_ok=True)

    # fig3: macro-F1 and balanced accuracy on test, A vs B
    names = [n for n, _ in MODELS if n in a and n in b]
    labels = dict(MODELS)
    fa = [a[n]["test"]["macro_f1"] for n in names]
    fb = [b[n]["test"]["macro_f1"] for n in names]
    x = np.arange(len(names))
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    ax = axes[0]
    ax.bar(x - 0.2, fa, 0.4, label="A: official run split", color="#1565c0")
    ax.bar(x + 0.2, fb, 0.4, label="B: random cycle split", color="#ef6c00")
    ax.set_xticks(x, [labels[n] for n in names], rotation=15)
    ax.set_ylabel("test macro-F1")
    ax.set_ylim(0, 1.0)
    ax.legend(fontsize=8)
    ax.set_title("Test macro-F1 by protocol")
    for i, (va, vb) in enumerate(zip(fa, fb)):
        ax.text(i - 0.2, va + 0.01, f"{va:.2f}", ha="center", fontsize=7)
        ax.text(i + 0.2, vb + 0.01, f"{vb:.2f}", ha="center", fontsize=7)

    ax = axes[1]
    ba = [a[n]["test"]["balanced_accuracy"] for n in names]
    bb = [b[n]["test"]["balanced_accuracy"] for n in names]
    ax.bar(x - 0.2, ba, 0.4, label="A", color="#1565c0")
    ax.bar(x + 0.2, bb, 0.4, label="B", color="#ef6c00")
    ax.set_xticks(x, [labels[n] for n in names], rotation=15)
    ax.set_ylabel("test balanced accuracy")
    ax.set_ylim(0, 1.0)
    ax.set_title("Test balanced accuracy by protocol")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig3_protocol_delta.png"), dpi=150)
    plt.close(fig)

    # fig4: pick the best protocol-A model by test balanced accuracy
    cands = [n for n, _ in MODELS if n in a and n != "majority"]
    best = max(cands, key=lambda n: a[n]["test"]["balanced_accuracy"])

    mats, note = [], None
    for key in ("A_official_run_split", "B_random_cycle_split"):
        model = protos[key]["models"][best]
        cm = model["test"]["confusion_matrix"]
        mat = np.array([[cm["tn"], cm["fp"]], [cm["fn"], cm["tp"]]], dtype=float)
        if model["test"].get("confusion_matrix_note"):
            k = len(model.get("seeds") or [0])
            mat /= k
            note = f"{labels[best]}: cell counts averaged over {k} seeds"
        mats.append(mat)
    vmax = max(m.max() for m in mats)

    fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.3))
    for ax, mat, split_name in zip(
            axes, mats, ("A: official run split", "B: random cycle split")):
        im = ax.imshow(mat, cmap="Blues", vmin=0, vmax=vmax)
        for (i, j), v in np.ndenumerate(mat):
            ax.text(j, i, f"{v:,.0f}", ha="center", va="center",
                    color="white" if v > vmax / 2 else "black", fontsize=10)
        ax.set_xticks([0, 1], ["pred bad", "pred good"])
        ax.set_yticks([0, 1], ["true bad", "true good"])
        ax.set_title(f"{split_name}\n{labels[best]} (test)", fontsize=9)
    fig.subplots_adjust(left=0.09, right=0.86, top=0.85, bottom=0.2, wspace=0.25)
    fig.colorbar(im, cax=fig.add_axes([0.9, 0.2, 0.02, 0.6]))
    if note:
        fig.text(0.5, 0.03, note, ha="center", fontsize=7, color="0.3")
    fig.savefig(os.path.join(FIG, "fig4_confusion.png"), dpi=150)
    plt.close(fig)

    print(f"figures written for best-A model: {best}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
