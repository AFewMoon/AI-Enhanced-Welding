"""E3 合成沙盘：同一个「Otsu 基线」，四种说法，读数差了两个数量级。

生成 40 张焊缝式 X 射线合成图（背景 + 焊缝带 + 颗粒噪声 + 2~4 个暗缺陷），掩膜即几何真值。

对四档「缺陷对比度」分别算四个数：
    naive_otsu   把 Otsu 直接套在整幅图上（真实现场最常见的一行代码）
    band_otsu    去掉背景后只在焊缝带内取 Otsu（多一步结构先验）
    loo          在 9 折上选一个全局固定阈值，测第 10 折（10 折留一）
    oracle       每张图各自选最优阈值（不可诚实获得的上界）

四个数之间的差别，就是「同一个名字、不同做法、不同协议」造成的读数差。

产物：results/e3.json
注意：全部为合成数据，只演示做法与协议的影响，不代表任何真实数据集上的成绩。
"""
from __future__ import annotations

import json

import numpy as np

import common as C

N_IMAGES = 40
SIDE = 512
FOLDS = 10
GRID = np.linspace(0.05, 0.95, 91)
CONTRASTS = (1.0, 0.7, 0.45, 0.3)


def synth(index: int, contrast: float = 1.0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """返回 (灰度图 float32, 真值掩膜 bool, 焊缝带掩膜 bool)。"""
    rng = np.random.default_rng(2026 + index)
    yy, xx = np.mgrid[0:SIDE, 0:SIDE].astype(np.float32)

    base = 0.82 + 0.05 * (xx / SIDE) - 0.04 * (yy / SIDE)
    image = base + rng.normal(0, 0.02, (SIDE, SIDE))

    seam_y = SIDE / 2 + 12 * np.sin(xx / 90.0)
    band = np.abs(yy - seam_y) < 86
    ripple = 0.03 * np.sin(xx / 7.0)
    image[band] = 0.58 + ripple[band] + rng.normal(0, 0.045, band.sum())

    mask = np.zeros((SIDE, SIDE), dtype=bool)
    for _ in range(int(rng.integers(2, 5))):
        cx, cy = rng.uniform(90, SIDE - 90, 2)
        if rng.random() < 0.65:  # 气孔：圆
            radius = rng.uniform(9, 16)
            blob = (xx - cx) ** 2 + (yy - cy) ** 2 < radius**2
            depth = 0.36
        else:  # 夹渣：椭圆
            rx, ry = rng.uniform(15, 28), rng.uniform(7, 11)
            angle = rng.uniform(0, np.pi)
            u = (xx - cx) * np.cos(angle) + (yy - cy) * np.sin(angle)
            v = -(xx - cx) * np.sin(angle) + (yy - cy) * np.cos(angle)
            blob = (u / rx) ** 2 + (v / ry) ** 2 < 1
            depth = 0.44
        image[blob] = (0.58 - depth * contrast) + rng.normal(0, 0.02 * contrast, blob.sum())
        mask |= blob

    image = np.clip(image, 0, 1).astype(np.float32)
    return image, mask, band


def otsu(values: np.ndarray) -> float:
    """经典 Otsu：在 256 个灰度级里找类间方差最大的分割点。"""
    hist, edges = np.histogram(values, bins=256, range=(0.0, 1.0))
    centers = (edges[:-1] + edges[1:]) / 2
    total = float(hist.sum())
    w0 = np.cumsum(hist) / total
    cum = np.cumsum(hist)
    cm = np.cumsum(hist * centers)
    with np.errstate(divide="ignore", invalid="ignore"):
        m0 = cm / np.maximum(cum, 1)
        m1 = (cm[-1] - cm) / np.maximum(total - cum, 1)
    between = np.nan_to_num(w0 * (1 - w0) * (m0 - m1) ** 2)
    return float(centers[int(np.argmax(between))])


def predict(image: np.ndarray, threshold: float) -> np.ndarray:
    """暗缺陷极性：灰度低于阈值为缺陷。"""
    return image <= threshold


def local_mean(image: np.ndarray, window: int = 51) -> np.ndarray:
    """积分图求局部均值，用于背景校正（不引入 scipy）。"""
    pad = window // 2
    padded = np.pad(image.astype(np.float64), pad, mode="edge")
    integral = np.pad(padded.cumsum(0).cumsum(1), ((1, 0), (1, 0)))
    return (
        integral[window:, window:]
        - integral[:-window, window:]
        - integral[window:, :-window]
        + integral[:-window, :-window]
    ) / (window * window)


def dice(pred: np.ndarray, truth: np.ndarray) -> float:
    inter = np.logical_and(pred, truth).sum()
    return float(2 * inter / (pred.sum() + truth.sum())) if pred.sum() + truth.sum() else 1.0


def run_level(contrast: float) -> dict:
    data = [synth(i, contrast) for i in range(N_IMAGES)]
    images = np.stack([item[0] for item in data])
    masks = np.stack([item[1] for item in data])
    bands = np.stack([item[2] for item in data])

    # 做法一：整幅图直接 Otsu
    naive = [dice(predict(img, otsu(img)), m) for img, m in zip(images, masks)]
    # 做法二：只在焊缝带内取 Otsu（带掩膜来自合成设定，相当于先做了结构定位）
    band_scores = []
    for img, band, m in zip(images, bands, masks):
        thr = otsu(img[band])
        band_scores.append(dice(predict(img, thr) & band, m))
    # 做法三：先背景校正（局部均值 - 原图，缺陷变正），再在焊缝带内取 Otsu
    tophat_scores = []
    for img, band, m in zip(images, bands, masks):
        residual = local_mean(img) - img
        thr = otsu(residual[band])
        tophat_scores.append(dice((residual > thr) & band, m))
    # 做法四/五：固定阈值在 9 折上选，测第 10 折；以及逐图 oracle
    table = np.array([[dice(predict(img, t), m) for t in GRID] for img, m in zip(images, masks)])
    oracle = float(table[np.arange(N_IMAGES), table.argmax(axis=1)].mean())

    folds, loo = [], []
    for fold in range(FOLDS):
        held = np.arange(N_IMAGES) % FOLDS == fold
        pick = int(table[~held].mean(axis=0).argmax())
        score = float(table[held, pick].mean())
        loo.append(score)
        folds.append({"fold": fold + 1, "threshold": round(float(GRID[pick]), 3), "dice_held_out": round(score, 4)})
    loo = np.asarray(loo)
    return {
        "contrast": contrast,
        "naive_otsu": {
            "dice_mean": round(float(np.mean(naive)), 4),
            "threshold_mean": round(float(np.mean([otsu(img) for img in images])), 3),
        },
        "band_otsu": {
            "dice_mean": round(float(np.mean(band_scores)), 4),
        },
        "tophat_otsu": {
            "dice_mean": round(float(np.mean(tophat_scores)), 4),
        },
        "loo": {
            "dice_mean": round(float(loo.mean()), 4),
            "dice_std": round(float(loo.std(ddof=1)), 4),
            "dice_min": round(float(loo.min()), 4),
            "dice_max": round(float(loo.max()), 4),
            "folds": folds,
        },
        "oracle": {
            "dice_mean": round(oracle, 4),
            "threshold_min": round(float(GRID[table.argmax(axis=1)].min()), 3),
            "threshold_max": round(float(GRID[table.argmax(axis=1)].max()), 3),
        },
        "spread_naive_to_oracle": round(oracle - float(np.mean(naive)), 4),
        "protocol_gap": round(oracle - float(loo.mean()), 4),
        "defect_area_share": round(float(masks.mean()), 4),
    }


def main() -> None:
    C.ensure_dirs()
    levels = [run_level(c) for c in CONTRASTS]
    report = {
        "synthetic": True,
        "generator": "welding-style X-ray: base gradient + seam band + gaussian grain + 2-4 dark defects",
        "images": N_IMAGES,
        "side": SIDE,
        "folds": FOLDS,
        "grid": {"min": float(GRID[0]), "max": float(GRID[-1]), "points": int(len(GRID))},
        "contrast_levels": list(CONTRASTS),
        "levels": levels,
    }
    (C.RESULTS / "e3.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"{'contrast':>9} {'naive':>8} {'band':>8} {'tophat':>8} {'tuned':>8} {'oracle':>8} {'spread':>8}")
    for lv in levels:
        print(
            f"{lv['contrast']:>9.2f} {lv['naive_otsu']['dice_mean']:>8.4f} "
            f"{lv['band_otsu']['dice_mean']:>8.4f} {lv['tophat_otsu']['dice_mean']:>8.4f} "
            f"{lv['loo']['dice_mean']:>8.4f} {lv['oracle']['dice_mean']:>8.4f} "
            f"{lv['spread_naive_to_oracle']:>8.4f}"
        )


if __name__ == "__main__":
    main()
