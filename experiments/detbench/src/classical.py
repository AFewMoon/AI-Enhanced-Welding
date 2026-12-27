"""经典检测基线 C1–C5：Otsu / 背景校正 Otsu / Sauvola / DoG / Top-hat。

只依赖 numpy + Pillow。输出与深度模型同格式的预测（Defect 单类），
参数在对应协议的 val 上选，test 冻结。
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
from PIL import Image

import common as C
import eval as E
from cc import connected_components

EPS = 1e-6


# ---------- 基础图像算子 ----------
def load_gray(path) -> np.ndarray:
    with Image.open(C.lp(path)) as im:
        return np.asarray(im.convert("L"), dtype=np.float32)


def _shift(a: np.ndarray, dy: int, dx: int, fill=0) -> np.ndarray:
    h, w = a.shape
    out = np.full_like(a, fill)
    ys0, ys1 = max(0, dy), min(h, h + dy)
    xs0, xs1 = max(0, dx), min(w, w + dx)
    out[ys0:ys1, xs0:xs1] = a[max(0, -dy): h - max(0, dy), max(0, -dx): w - max(0, dx)]
    return out


def _separable_minmax(a: np.ndarray, r: int, is_min: bool) -> np.ndarray:
    """方形窗 min/max（分离式，边缘复制）。"""
    op = np.minimum if is_min else np.maximum
    out = a
    for d in range(1, r + 1):
        out = op(out, _shift(out, 0, d, fill=np.inf if is_min else -np.inf))
        out = op(out, _shift(out, 0, -d, fill=np.inf if is_min else -np.inf))
    out2 = out
    for d in range(1, r + 1):
        out2 = op(out2, _shift(out2, d, 0, fill=np.inf if is_min else -np.inf))
        out2 = op(out2, _shift(out2, -d, 0, fill=np.inf if is_min else -np.inf))
    return out2


def erode(mask: np.ndarray, r: int = 1) -> np.ndarray:
    return _separable_minmax(mask.astype(np.float32), r, True) > 0.5


def dilate(mask: np.ndarray, r: int = 1) -> np.ndarray:
    return _separable_minmax(mask.astype(np.float32), r, False) > 0.5


def opening(mask, r=1):
    return dilate(erode(mask, r), r)


def closing(mask, r=1):
    return erode(dilate(mask, r), r)


def box_mean(img: np.ndarray, win: int) -> np.ndarray:
    h, w = img.shape
    r = win // 2
    ii = np.pad(img, ((1, 0), (1, 0))).cumsum(0).cumsum(1)
    ys = np.arange(h)
    xs = np.arange(w)
    y0, y1 = np.clip(ys - r, 0, h), np.clip(ys + r + 1, 0, h)
    x0, x1 = np.clip(xs - r, 0, w), np.clip(xs + r + 1, 0, w)
    s = ii[y1][:, x1] - ii[y0][:, x1] - ii[y1][:, x0] + ii[y0][:, x0]
    area = (y1 - y0)[:, None] * (x1 - x0)[None, :]
    return s / np.maximum(area, 1)


def box_std(img: np.ndarray, win: int) -> tuple[np.ndarray, np.ndarray]:
    m = box_mean(img, win)
    m2 = box_mean(img * img, win)
    return m, np.sqrt(np.maximum(m2 - m * m, 0))


def otsu(gray: np.ndarray) -> float:
    hist = np.bincount(np.clip(gray, 0, 255).astype(np.uint8).ravel(), minlength=256).astype(np.float64)
    total = hist.sum()
    if total == 0:
        return 127.0
    prob = hist / total
    omega = np.cumsum(prob)
    mu = np.cumsum(prob * np.arange(256))
    den = omega * (1 - omega)
    with np.errstate(divide="ignore", invalid="ignore"):
        sigma = (mu[-1] * omega - mu) ** 2 / den
    sigma = np.nan_to_num(sigma)
    return float(np.argmax(sigma))


def gaussian(img: np.ndarray, sigma: float) -> np.ndarray:
    r = max(1, int(round(3 * sigma)))
    xs = np.arange(-r, r + 1)
    k = np.exp(-(xs ** 2) / (2 * sigma * sigma))
    k /= k.sum()
    pad = np.pad(img, ((0, 0), (r, r)), mode="edge")
    tmp = np.zeros_like(img, dtype=np.float64)
    for i, w in enumerate(k):
        tmp += w * pad[:, i: i + img.shape[1]]
    pad2 = np.pad(tmp, ((r, r), (0, 0)), mode="edge")
    out = np.zeros_like(tmp)
    for i, w in enumerate(k):
        out += w * pad2[i: i + img.shape[0], :]
    return out


# ---------- 算法 ----------
def build(algo: str, cfg: dict):
    """返回 (mask, score_map, thr)。score_map 用于连通域置信度排序。"""
    def f(gray: np.ndarray):
        g = gray.astype(np.float32) / 255.0
        pol = cfg.get("polarity", "dark")
        if algo == "otsu":
            t = otsu(gray) / 255.0
            mask = g <= t if pol == "dark" else g >= t
            return mask, np.abs(g - t), t
        if algo == "otsu_bg":
            bg = box_mean(g, cfg.get("win", 101))
            norm = np.clip(g / np.maximum(bg, EPS), 0, 2) / 2
            tn = otsu(norm * 255) / 255.0
            mask = norm <= tn if pol == "dark" else norm >= tn
            return mask, np.abs(norm - tn), tn
        if algo == "sauvola":
            win = cfg.get("win", 51)
            k = cfg.get("k", 0.2)
            mean, std = box_std(g, win)
            t = mean * (1 + k * (std / 0.5 - 1))
            mask = g <= t if pol == "dark" else g >= t
            return mask, np.abs(g - t), float(t.mean())
        if algo == "dog":
            s1 = cfg.get("sigma", 1.5)
            s2 = cfg.get("sigma2", s1 * 1.6)
            resp = np.abs(gaussian(g, s1) - gaussian(g, s2))
            thr = cfg.get("k", 2.0) * resp.std()
            return resp > thr, resp, float(thr)
        if algo == "tophat":
            r = cfg.get("radius", 15)
            if pol == "dark":
                resp = closing(g, r) - g
            else:
                resp = g - opening(g, r)
            tn = otsu((np.clip(resp, 0, 1) * 255)) / 255.0
            return resp >= tn, resp, tn
        if algo == "roi_anom":
            # 亮焊缝 ROI（取最大亮连通域并外扩）+ ROI 内局部亮度异常
            t = otsu(gray) / 255.0
            bead = closing(g >= t, 5)
            comps = connected_components(bead)
            if not comps:
                return np.zeros(gray.shape, bool), np.zeros_like(g), 0.0
            big = max(comps, key=lambda c: c["size"])
            roi = np.zeros(gray.shape, bool)
            roi[big["y0"]: big["y1"] + 1, big["x0"]: big["x1"] + 1] = True
            roi = dilate(roi, cfg.get("dilate", 12))
            win = cfg.get("win", 31)
            k = cfg.get("k", 1.5)
            mean, std = box_std(g, win)
            if pol == "dark":
                anom = g < mean - k * std
                score = np.clip(mean - g, 0, None)
            else:
                anom = g > mean + k * std
                score = np.clip(g - mean, 0, None)
            return anom & roi, score, float(k)
        raise ValueError(algo)
    return f


CLOSE_RS = (0,)  # 区域合并不适用于像素级掩膜（闭运算会吞掉整条焊缝），保留接口

ALGOS = {
    "otsu": [{"polarity": p} for p in ("dark", "bright")],
    "otsu_bg": [{"polarity": p, "win": w} for p in ("dark", "bright") for w in (51, 151)],
    "sauvola": [{"polarity": p, "k": k, "win": 51} for p in ("dark", "bright") for k in (0.1, 0.2, 0.3)],
    "dog": [{"sigma": s, "k": k} for s in (1.5, 3.0) for k in (2.0, 2.5, 3.0)],
    "tophat": [{"polarity": p, "radius": r} for p in ("dark", "bright") for r in (7, 15)],
    "roi_anom": [{"polarity": p, "k": k, "win": w}
                 for p in ("dark", "bright") for k in (1.5, 2.0) for w in (31, 61)],
}


def components_to_boxes(mask: np.ndarray, score: np.ndarray, min_area: int = 20):
    h, w = mask.shape
    out = []
    for c in connected_components(mask):
        if c["size"] < min_area:
            continue
        x1, y1, x2, y2 = c["x0"], c["y0"], c["x1"] + 1, c["y1"] + 1
        if x2 - x1 < 2 or y2 - y1 < 2:
            continue
        sub = score[c["y0"]:c["y1"] + 1, c["x0"]:c["x1"] + 1]
        sm = mask[c["y0"]:c["y1"] + 1, c["x0"]:c["x1"] + 1]
        sc = float(sub[sm].mean()) if sm.any() else float(c["size"])
        out.append([2, sc, float(x1), float(y1), float(min(x2, w)), float(min(y2, h))])
    return out


def expand_cfgs(cfgs: list[dict]) -> list[dict]:
    """每个基础配置叠加区域合并闭运算半径 close_r（0 = 不合并，15 = 合并邻近气孔成区域）。"""
    out = []
    for cfg in cfgs:
        for cr in CLOSE_RS:
            out.append({**cfg, "close_r": cr})
    return out


def predict_all(img_dir: Path, algo: str, cfg: dict, limit: int | None = None):
    fn = build(algo, cfg)
    preds, masks, times = {}, {}, []
    names = sorted(n for n in C.listdir(img_dir) if n.lower().endswith((".jpg", ".png", ".jpeg")))
    if limit:
        names = names[:limit]
    for n in names:
        t0 = time.perf_counter()
        gray = load_gray(img_dir / n)
        mask, score, _ = fn(gray)
        mask = opening(mask, 1)
        mask = closing(mask, 1)
        cr = int(cfg.get("close_r", 0))
        if cr:
            mask = closing(mask, cr)
        boxes = components_to_boxes(mask, score)
        ms = (time.perf_counter() - t0) * 1000
        preds[Path(n).stem] = boxes
        masks[Path(n).stem] = mask
        times.append(ms)
    return preds, masks, times


def load_gts(img_dir: Path, lab_dir: Path, mask: bool = False):
    gts, gt_masks = {}, {}
    for n in sorted(C.listdir(lab_dir)):
        if not n.endswith(".txt"):
            continue
        c, x, y, w, h = 0, 0, 0, 0, 0
        boxes = []
        for line in C.read_text(lab_dir / n).splitlines():
            p = line.split()
            if len(p) != 5:
                continue
            cls, x, y, w, h = int(float(p[0])), *map(float, p[1:])
            if cls != 2:
                continue
            boxes.append([2, 1.0, (x - w / 2) * 640, (y - h / 2) * 640,
                          (x + w / 2) * 640, (y + h / 2) * 640])
        gts[Path(n).stem] = boxes
        if mask:
            m = np.zeros((640, 640), dtype=bool)
            for _, _, x1, y1, x2, y2 in boxes:
                m[int(y1):int(np.ceil(y2)), int(x1):int(np.ceil(x2))] = True
            gt_masks[Path(n).stem] = m
    return gts, gt_masks


def dice(pred_masks, gt_masks) -> float:
    vals = []
    for k, g in gt_masks.items():
        p = pred_masks.get(k)
        if p is None:
            continue
        inter = np.logical_and(p, g).sum()
        vals.append(2 * inter / max(p.sum() + g.sum(), 1))
    return float(np.mean(vals)) if vals else 0.0


def run_protocol(protocol: str, out_dir: Path, acc: list | None = None):
    pdir = C.PROCESSED / protocol
    val_gts, _ = load_gts(pdir / "valid" / "images", pdir / "valid" / "labels")
    test_gts, test_masks = load_gts(pdir / "test" / "images", pdir / "test" / "labels", mask=True)
    rows = []
    for algo, cfgs in ALGOS.items():
        best = None
        for cfg in expand_cfgs(cfgs):
            preds, _, _ = predict_all(pdir / "valid" / "images", algo, cfg)
            ap50 = E.evaluate(preds, val_gts, classes=(2,))["per_class"][2]["ap50"]
            if best is None or ap50 > best[0]:
                best = (ap50, cfg)
        val_ap, cfg = best
        preds, masks, times = predict_all(pdir / "test" / "images", algo, cfg)
        res = E.evaluate(preds, test_gts, classes=(2,))
        conf, prf = E.best_conf(preds, test_gts, classes=(2,))
        d = dice(masks, test_masks)
        row = {
            "protocol": protocol,
            "algo": algo,
            "config": json.dumps(cfg, ensure_ascii=False),
            "val_ap50": round(val_ap, 4),
            "test_ap50": round(res["per_class"][2]["ap50"], 4),
            "test_precision": round(prf["precision"], 4),
            "test_recall": round(prf["recall"], 4),
            "test_f1": round(prf["f1"], 4),
            "conf": conf,
            "pixel_dice": round(d, 4),
            "ms_median": round(float(np.median(times)), 2),
        }
        rows.append(row)
        if acc is not None:
            acc.append(row)
            C.write_csv(C.RESULTS / "classical.csv", acc)  # 每个算法落盘一次，防中断丢结果
        C.write_json(out_dir / f"classical_{algo}.json", preds)
        print(protocol, row, flush=True)
    return rows


def main():
    ap = argparse.ArgumentParser(description="经典检测基线 C1–C5")
    ap.add_argument("--protocol", choices=C.PROTOCOLS + ("both",), default="both")
    args = ap.parse_args()
    C.ensure_dirs()
    out_root = C.RESULTS / "predictions"
    rows = []
    acc: list = []
    protos = C.PROTOCOLS if args.protocol == "both" else (args.protocol,)
    for p in protos:
        out = out_root / p
        out.mkdir(parents=True, exist_ok=True)
        rows += run_protocol(p, out, acc)
    C.write_csv(C.RESULTS / "classical.csv", rows)
    print(f"写入 {C.RESULTS / 'classical.csv'}")


if __name__ == "__main__":
    main()
