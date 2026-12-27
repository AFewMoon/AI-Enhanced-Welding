"""把 E1/E2/E3 的结果画成 6 张图，供幻灯片直接引用。

约定：图内文字用英文（避免字体缺字），配色与 deck 一致（teal #009682）。
输出：figures/fig1…fig6.png，dpi=220，尺寸按幻灯片图位比例（约 1.44:1）设计。
"""
from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle

import common as C
from e3_sandbox import dice as _dice, local_mean, otsu, predict, synth

TEAL = "#009682"
TEAL_DEEP = "#00735F"
INK = "#141414"
MUTED = "#6B6B6B"
SLATE = "#939FB5"
LINE = "#DCDCDC"
WARN = "#B51E00"
TINT = "#F4FAFD"

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "axes.edgecolor": LINE,
        "axes.labelcolor": MUTED,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "axes.titlecolor": INK,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "savefig.dpi": 220,
    }
)


def load(name: str) -> dict:
    return json.loads((C.RESULTS / name).read_text(encoding="utf-8"))


def save(fig, name: str) -> None:
    fig.savefig(C.FIGURES / name, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("wrote", name)


def fig1(e1: dict) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.9, 4.0), gridspec_kw={"width_ratios": [1, 1.55]})
    splits = ["train", "valid", "test"]
    counts = [e1["counts"][s] for s in splits]
    images = [c["images"] for c in counts]
    ax1.bar(splits, images, color=[TEAL, SLATE, SLATE], width=0.55)
    for i, value in enumerate(images):
        ax1.text(i, value + 30, f"{value:,}", ha="center", color=INK, fontsize=9)
    ax1.set_title("images per split", loc="left", fontsize=10)
    ax1.set_ylim(0, max(images) * 1.25)
    ax1.set_yticks([])

    names = list(e1["class_names"])
    colors = [TEAL_DEEP, TEAL, SLATE]
    bottom = np.zeros(3)
    for cls, color in zip(names, colors):
        values = np.array([c["boxes_per_class"][cls] for c in counts])
        ax2.bar(splits, values, bottom=bottom, color=color, width=0.55, label=cls)
        bottom += values
    for i, total in enumerate(bottom):
        ax2.text(i, total + 60, f"{int(total):,} boxes", ha="center", color=INK, fontsize=9)
    ax2.set_title("boxes per class", loc="left", fontsize=10)
    ax2.legend(frameon=False, fontsize=8, loc="upper right")
    ax2.set_ylim(0, bottom.max() * 1.3)
    ax2.set_yticks([])
    fig.suptitle(
        "E1  inventory: 2,028 images / 5,686 boxes, no missing labels",
        x=0.02, ha="left", fontsize=10, color=INK,
    )
    save(fig, "fig1_split_inventory.png")


def fig2(e1: dict) -> None:
    fam = e1["families"]
    fig, axes = plt.subplots(1, 2, figsize=(6.9, 3.6))
    for ax, key, title in (
        (axes[0], "families", "source families shared with train"),
        (axes[1], "images", "images whose family appears in train"),
    ):
        names = ["valid", "test"]
        leaked = [fam[s]["families_in_train"] if key == "families" else fam[s]["images_leaked"] for s in names]
        total = [fam[s]["families"] if key == "families" else fam[s]["images"] for s in names]
        clean = [t - l for t, l in zip(total, leaked)]
        x = np.arange(2)
        ax.bar(x, leaked, color=WARN, width=0.5, label="leaked")
        ax.bar(x, clean, bottom=leaked, color="#E6E6E6", width=0.5, label="clean")
        for i, (l, t) in enumerate(zip(leaked, total)):
            ax.text(i, t + max(total) * 0.03, f"{l}/{t}  {l/t:.0%}", ha="center", fontsize=9, color=INK)
        ax.set_xticks(x, names)
        ax.set_title(title, loc="left", fontsize=9.5)
        ax.set_ylim(0, max(total) * 1.22)
        ax.set_yticks([])
        if key == "families":
            ax.legend(frameon=False, fontsize=8, loc="upper left", bbox_to_anchor=(0, 1.0))
    fig.suptitle("E1  the official split is not group-disjoint", x=0.02, ha="left", fontsize=10, color=INK)
    save(fig, "fig2_family_leak.png")


def fig3(e2: dict) -> None:
    pairs = e2["pairs"][:3]
    fig, axes = plt.subplots(2, 3, figsize=(6.9, 4.3))
    for col, pair in enumerate(pairs):
        query = C.load_pil(C.image_path(pair["split"], pair["query"]))
        mate = C.load_pil(C.image_path("train", pair["mate"]))
        axes[0, col].imshow(query)
        axes[0, col].set_title(f'{pair["query_label"]} · {pair["split"]}', fontsize=8.5, color=WARN)
        axes[1, col].imshow(mate)
        axes[1, col].set_title(f'{pair["mate_label"]} · train', fontsize=8.5, color=TEAL_DEEP)
        for row in range(2):
            axes[row, col].set_xticks([])
            axes[row, col].set_yticks([])
            for spine in axes[row, col].spines.values():
                spine.set_color(LINE)
    fig.suptitle(
        "E2  nearest train neighbour of a valid/test image (same source, different file)",
        x=0.02, ha="left", fontsize=10, color=INK,
    )
    save(fig, "fig3_leak_pairs.png")


def fig4(e2: dict) -> None:
    fig, ax = plt.subplots(figsize=(6.4, 3.9))
    groups = ["all", "leaked", "clean"]
    x = np.arange(2)
    width = 0.24
    colors = [INK, WARN, TEAL]
    for j, (group, color) in enumerate(zip(groups, colors)):
        values = []
        for split in ("valid", "test"):
            if group == "all":
                values.append(e2["splits"][split]["accuracy_all"])
            else:
                values.append(e2["splits"][split][f"accuracy_{group}"])
        bars = ax.bar(x + (j - 1) * width, values, width=width, color=color, label=group)
        for bar, value in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width() / 2, value + 0.012, f"{value:.0%}", ha="center", fontsize=8.5, color=INK)
    ax.axhline(1 / 3, color=SLATE, lw=0.8, ls=":")
    ax.text(1.42, 1 / 3 + 0.01, "chance", fontsize=7.5, color=SLATE, ha="right")
    ax.set_xticks(x, [f'valid (n={e2["splits"]["valid"]["images"]})', f'test (n={e2["splits"]["test"]["images"]})'])
    ax.set_ylim(0, 0.85)
    ax.set_ylabel("image-level 5-NN accuracy")
    ax.legend(frameon=False, ncol=3, fontsize=8.5, loc="upper left", bbox_to_anchor=(0, 1.12))
    ax.set_title("E2  accuracy is easier where the family leaked", loc="left", fontsize=10)
    save(fig, "fig4_knn_gap.png")


def fig5(e3: dict) -> None:
    """合成沙盘定性图：灰图 + 真值红轮廓 + 预测青色半透明叠加。"""
    from matplotlib.colors import ListedColormap

    contrasts = [1.0, 0.7, 0.45]
    fig, axes = plt.subplots(len(contrasts), 3, figsize=(6.6, 6.0))
    headers = ["image, true defect outlined", "bg-corrected Otsu", "naive Otsu"]
    pred_cmap = ListedColormap([TEAL])
    for row, contrast in enumerate(contrasts):
        image, mask, band = synth(7, contrast)
        residual = local_mean(image) - image
        pred_tophat = (residual > otsu(residual[band])) & band
        pred_naive = predict(image, otsu(image))
        panels = [None, pred_tophat, pred_naive]
        for col, pred in enumerate(panels):
            ax = axes[row, col]
            ax.imshow(image, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
            if pred is not None:
                overlay = np.ma.masked_where(~pred, pred.astype(float))
                ax.imshow(overlay, cmap=pred_cmap, vmin=0, vmax=1, alpha=0.55, interpolation="nearest")
                ax.set_xlabel(f"Dice {_dice(pred, mask):.2f}", fontsize=7.5, color=MUTED)
            else:
                ax.set_xlabel("truth (red)", fontsize=7.5, color=MUTED)
            ax.contour(mask.astype(float), levels=[0.5], colors=[WARN], linewidths=1.0)
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_color(LINE)
            if row == 0:
                ax.set_title(headers[col], fontsize=8.5, color=INK)
        axes[row, 0].set_ylabel(f"contrast {contrast}", fontsize=8, color=MUTED)
    fig.suptitle(
        "E3  one image, one Otsu call: where you apply it decides the reading",
        x=0.02, ha="left", fontsize=10, color=INK,
    )
    fig.tight_layout()
    save(fig, "fig5_sandbox_samples.png")


def fig6(e3: dict) -> None:
    fig, ax = plt.subplots(figsize=(6.6, 3.6))
    levels = e3["levels"]
    x = np.arange(len(levels))
    width = 0.2
    series = [
        ("naive Otsu (whole image)", [lv["naive_otsu"]["dice_mean"] for lv in levels], SLATE),
        ("bg-corrected Otsu", [lv["tophat_otsu"]["dice_mean"] for lv in levels], "#7CC6BC"),
        ("fixed thr, tuned on 9 folds", [lv["loo"]["dice_mean"] for lv in levels], TEAL_DEEP),
        ("per-image oracle", [lv["oracle"]["dice_mean"] for lv in levels], WARN),
    ]
    for j, (label, values, color) in enumerate(series):
        bars = ax.bar(x + (j - 1.5) * width, values, width=width, color=color, label=label)
        for bar, value in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width() / 2, value + 0.02, f"{value:.2f}",
                    ha="center", fontsize=6.8, color=INK)
    ax.set_xticks(x, [f'{lv["contrast"]:.2f}' for lv in levels])
    ax.set_xlabel("defect contrast level (1.0 = clear, 0.3 = faint)", fontsize=8.5)
    ax.set_ylabel("Dice", fontsize=8.5)
    ax.set_ylim(0, 1.22)
    ax.legend(frameon=False, ncol=2, fontsize=7.5, loc="upper left",
              bbox_to_anchor=(-0.01, 1.06), handlelength=1.2, columnspacing=1.2)
    ax.set_title(
        "E3  one baseline, four protocols: Dice from 0.03 to 1.00",
        loc="left", fontsize=10, pad=26,
    )
    save(fig, "fig6_protocol_spread.png")


def main() -> None:
    C.ensure_dirs()
    fig1(load("e1.json"))
    fig2(load("e1.json"))
    fig3(load("e2.json"))
    fig4(load("e2.json"))
    e3 = load("e3.json")
    fig5(e3)
    fig6(e3)


if __name__ == "__main__":
    main()
