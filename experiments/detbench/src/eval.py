"""统一评测：101 点插值 AP、P/R/F1、按家族的 bootstrap。

所有模型（ultralytics / torchvision / 经典算法）都先 dump 成同一种预测格式：
    {image_id: [[cls, score, x1, y1, x2, y2], ...]}
再做同一套评估，避免各框架 val 口径不一。
"""
from __future__ import annotations

import numpy as np

IOU_THRS = [round(0.5 + 0.05 * i, 2) for i in range(10)]


def xywhn_to_xyxy(box, w=640, h=640):
    c, x, y, bw, bh = box
    return c, (x - bw / 2) * w, (y - bh / 2) * h, (x + bw / 2) * w, (y + bh / 2) * h


def iou_matrix(a, b) -> np.ndarray:
    a = np.asarray(a, dtype=np.float32).reshape(-1, 4)
    b = np.asarray(b, dtype=np.float32).reshape(-1, 4)
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)), dtype=np.float32)
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    aa = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    bb = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    union = aa[:, None] + bb[None, :] - inter
    return inter / np.maximum(union, 1e-9)


def _ap_101(recall: np.ndarray, precision: np.ndarray) -> float:
    if len(recall) == 0:
        return 0.0
    mrec = np.concatenate(([0.0], recall, [1.0]))
    mpre = np.concatenate(([0.0], precision, [0.0]))
    for i in range(len(mpre) - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])
    grid = np.linspace(0, 1, 101)
    idx = np.searchsorted(mrec, grid, side="left")
    idx = np.clip(idx, 0, len(mpre) - 1)
    return float(mpre[idx].mean())


def evaluate(preds: dict, gts: dict, classes=(0, 1, 2), iou_thrs=IOU_THRS) -> dict:
    """preds/gts: {image_id: [[cls, score, x1,y1,x2,y2], ...]}。"""
    out = {"per_class": {}, "per_iou": {}, "mAP50": 0.0, "mAP50_95": 0.0}
    img_ids = sorted(gts)
    for c in classes:
        gt_c = {i: [np.array([b[2], b[3], b[4], b[5]], dtype=np.float32)
                    for b in gts[i] if int(b[0]) == c] for i in img_ids}
        npos = sum(len(v) for v in gt_c.values())
        dets = []
        for i in img_ids:
            for b in preds.get(i, []):
                if int(b[0]) == c:
                    dets.append((float(b[1]), i, np.array(b[2:], dtype=np.float32)))
        dets.sort(key=lambda t: -t[0])
        aps = []
        for t in iou_thrs:
            if npos == 0:
                aps.append(0.0)
                continue
            used = {i: np.zeros(len(gt_c[i]), dtype=bool) for i in img_ids}
            tp = np.zeros(len(dets), dtype=np.float32)
            fp = np.zeros(len(dets), dtype=np.float32)
            for k, (_, i, box) in enumerate(dets):
                g = gt_c[i]
                if len(g) == 0:
                    fp[k] = 1
                    continue
                ious = iou_matrix(box[None, :], g)[0]
                order = np.argsort(-ious)
                match = -1
                for gi in order:
                    if ious[gi] < t:
                        break
                    if not used[i][gi]:
                        match = gi
                        break
                if match >= 0:
                    used[i][match] = True
                    tp[k] = 1
                else:
                    fp[k] = 1
            ctp = np.cumsum(tp)
            cfp = np.cumsum(fp)
            rec = ctp / npos
            prec = ctp / np.maximum(ctp + cfp, 1e-9)
            aps.append(_ap_101(rec, prec))
        out["per_class"][c] = {
            "ap50": aps[0],
            "ap50_95": float(np.mean(aps)),
            "ap75": aps[5],
            "n_gt": npos,
            "n_det": int(sum(1 for i in img_ids for b in preds.get(i, []) if int(b[0]) == c)),
        }
        out["per_iou"][c] = aps
    out["mAP50"] = float(np.mean([out["per_class"][c]["ap50"] for c in classes]))
    out["mAP50_95"] = float(np.mean([out["per_class"][c]["ap50_95"] for c in classes]))
    return out


def prf_at_conf(preds: dict, gts: dict, conf: float, iou_thr: float = 0.5, classes=(0, 1, 2)) -> dict:
    """固定 conf 下的宏平均 P/R/F1（IoU 0.5，一对一贪心）。"""
    tp = fp = fn = 0
    for c in classes:
        for i, g in gts.items():
            gl = [b for b in g if int(b[0]) == c]
            pl = [b for b in preds.get(i, []) if int(b[0]) == c and b[1] >= conf]
            gbox = np.array([[b[2], b[3], b[4], b[5]] for b in gl], dtype=np.float32).reshape(-1, 4)
            pbox = np.array([[b[2], b[3], b[4], b[5]] for b in pl], dtype=np.float32).reshape(-1, 4)
            if len(pbox) == 0:
                fn += len(gbox)
                continue
            m = iou_matrix(pbox, gbox)
            used = np.zeros(len(gbox), dtype=bool)
            for pi in np.argsort(-m.max(axis=1) if len(gbox) else np.zeros(len(pbox))):
                if len(gbox) == 0:
                    fp += 1
                    continue
                gi = int(np.argmax(np.where(used, -1, m[pi])))
                if m[pi, gi] >= iou_thr and not used[gi]:
                    used[gi] = True
                    tp += 1
                else:
                    fp += 1
            fn += int((~used).sum())
    p = tp / max(tp + fp, 1)
    r = tp / max(tp + fn, 1)
    f1 = 2 * p * r / max(p + r, 1e-9)
    return {"precision": p, "recall": r, "f1": f1, "tp": tp, "fp": fp, "fn": fn}


def best_conf(preds: dict, gts: dict, classes=(0, 1, 2)) -> tuple[float, dict]:
    best = (0.25, {"f1": -1})
    for conf in np.arange(0.05, 0.96, 0.05):
        m = prf_at_conf(preds, gts, float(conf), classes=classes)
        if m["f1"] > best[1]["f1"]:
            best = (float(conf), m)
    return best


def bootstrap_map(preds: dict, gts: dict, families: dict, reps: int = 1000, seed: int = 0, classes=(0, 1, 2)):
    """按家族重采样 test 图，返回 mAP50 / mAP50-95 的 95% CI 与均值。"""
    rng = np.random.default_rng(seed)
    fam2imgs: dict[str, list[str]] = {}
    for i, f in families.items():
        fam2imgs.setdefault(f, []).append(i)
    fams = sorted(fam2imgs)
    vals50, vals5095 = [], []
    for _ in range(reps):
        pick = rng.choice(len(fams), size=len(fams), replace=True)
        imgs = [i for k in pick for i in fam2imgs[fams[k]]]
        sub_g = {i: gts[i] for i in imgs}
        sub_p = {i: preds.get(i, []) for i in imgs}
        r = evaluate(sub_p, sub_g, classes=classes)
        vals50.append(r["mAP50"])
        vals5095.append(r["mAP50_95"])
    return {
        "mAP50_mean": float(np.mean(vals50)),
        "mAP50_ci": [float(np.percentile(vals50, 2.5)), float(np.percentile(vals50, 97.5))],
        "mAP50_95_mean": float(np.mean(vals5095)),
        "mAP50_95_ci": [float(np.percentile(vals5095, 2.5)), float(np.percentile(vals5095, 97.5))],
    }
