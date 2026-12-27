# -*- coding: utf-8 -*-
"""Figures for the small deep-network experiment (results/deep.json).

    python src/figures_deep.py
"""
import json
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"


def load(name):
    path = RESULTS / name
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def fig_arch(deep, base):
    """params vs test macro-F1, and mean test macro-F1 with seed spread."""
    models = deep["protocol_a"]["models"]
    names = [n for n in ["cnn_1d", "tcn", "transformer", "resnet1d"] if n in models]
    labels = {"cnn_1d": "1-D CNN", "tcn": "TCN", "transformer": "tiny Transformer",
              "resnet1d": "ResNet-1D"}
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8))

    ax = axes[0]
    for name in names:
        entry = models[name]
        params_k = entry["params"] / 1e3
        f1 = entry["test"]["macro_f1"]
        ax.scatter(params_k, f1, s=55, label=labels[name], zorder=3)
        ax.annotate(labels[name], (params_k, f1), textcoords="offset points",
                    xytext=(6, 5), fontsize=9)
    if base:
        ref = base["protocols"]["A_official_run_split"]["models"]
        for key, label, style in [("majority", "majority", ":"),
                                  ("logreg", "logistic reg.", "--"),
                                  ("hist_gbdt", "hist. GBDT", "--"),
                                  ("cnn_1d", "1-D CNN baseline", "-")]:
            ax.axhline(ref[key]["test"]["macro_f1"], color="grey", linestyle=style,
                       linewidth=1.1, label=label)
    ax.set_xlabel("trainable parameters (thousands)")
    ax.set_ylabel("test macro-F1, protocol A (5 seeds)")
    ax.set_title("parameter efficiency vs the non-deep baselines")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7.5, loc="lower right")

    ax = axes[1]
    x = np.arange(len(names))
    means = [models[n]["test"]["macro_f1"] for n in names]
    stds = [np.std(models[n]["seed_f1"], ddof=1) if len(models[n].get("seed_f1", [])) > 1 else 0.0
            for n in names]
    ax.bar(x, means, yerr=stds, capsize=4, color="#4C72B0", alpha=0.85,
           label="deep model (mean ± std over seeds)")
    if base:
        ax.axhline(base["protocols"]["A_official_run_split"]["models"]["cnn_1d"]["test"]["macro_f1"], color="C1",
                   linestyle="--", label="1-D CNN baseline (protocol A)")
    ax.set_xticks(x)
    ax.set_xticklabels([labels[n] for n in names], rotation=15)
    ax.set_ylabel("test macro-F1, protocol A")
    ax.set_title("same protocol, same test runs")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    out = FIGURES / "fig5_arch_compare.png"
    fig.savefig(out, dpi=200)
    plt.close(fig)
    print("saved", out)


def fig_cv(deep):
    """Per-fold macro-F1 of the run-level cross-validation."""
    cv = deep.get("run_cv")
    if not cv:
        print("no run_cv section; skipping fig6")
        return
    names = sorted(cv["summary"])
    labels = {"cnn_1d": "1-D CNN", "tcn": "TCN", "transformer": "tiny Transformer",
              "resnet1d": "ResNet-1D"}
    fig, ax = plt.subplots(figsize=(9.5, 4.8))
    data = []
    for name in names:
        folds = [fold["models"][name]["macro_f1"] for fold in cv["folds"]]
        data.append(folds)
        pos = names.index(name) + 1
        ax.scatter(np.full(len(folds), pos) + np.linspace(-0.08, 0.08, len(folds)),
                   folds, s=18, color="C0", alpha=0.65, zorder=3)
    ax.boxplot(data, widths=0.45, showfliers=False)
    a_f1 = []
    for n in names:
        entry = deep["protocol_a"]["models"].get(n)
        a_f1.append(entry["test"]["macro_f1"] if entry else np.nan)
    xs = [i + 1 for i, v in enumerate(a_f1) if not np.isnan(v)]
    ax.scatter(xs, [a_f1[i - 1] for i in xs], marker="D", color="C1", zorder=4,
               label="protocol A (official split)")
    ax.set_xticks(np.arange(1, len(names) + 1))
    ax.set_xticklabels([labels.get(n, n) for n in names], rotation=15)
    ax.set_ylabel("test macro-F1, run-level CV")
    n_folds = len(cv["folds"])
    ax.set_title(f"{n_folds}-fold run-level CV (run split)")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    out = FIGURES / "fig6_run_cv.png"
    fig.savefig(out, dpi=200)
    plt.close(fig)
    print("saved", out)


def main():
    FIGURES.mkdir(exist_ok=True)
    deep = load("deep.json")
    if not deep:
        raise SystemExit("results/deep.json missing - run src/deep.py first")
    base = load("baseline.json")
    fig_arch(deep, base)
    fig_cv(deep)


if __name__ == "__main__":
    main()
