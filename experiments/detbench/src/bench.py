"""速度基准：单图端到端推理延迟（CPU 侧，含图像解码与后处理）。

经典方法用 results/classical.csv 中家族协议的最优参数；深度学习用 runs/ 下已训练权重。
"""
from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np

import common as C


def _median_ms(times):
    t = sorted(times)
    return round(float(np.median(t)), 2), round(1000.0 / max(float(np.median(t)), 1e-6), 1)


def bench_classical(n: int) -> list[dict]:
    import classical as K

    rows = C.read_csv(C.RESULTS / "classical.csv")
    fam = {r["algo"]: r for r in rows if r["protocol"] == "families"}
    test_dir = C.PROCESSED / "families" / "test" / "images"
    names = sorted(nm for nm in C.listdir(test_dir) if nm.lower().endswith((".jpg", ".png")))[:n]
    out = []
    for algo, r in fam.items():
        cfg = json.loads(r["config"])
        fn = K.build(algo, cfg)
        times = []
        for nm in names:
            t0 = time.perf_counter()
            gray = K.load_gray(test_dir / nm)
            mask, score, _ = fn(gray)
            mask = K.opening(mask, 1)
            mask = K.closing(mask, 1)
            K.components_to_boxes(mask, score)
            times.append((time.perf_counter() - t0) * 1000)
        med, fps = _median_ms(times)
        out.append({"method": f"classical:{algo}", "device": "CPU float32", "ms_median": med, "fps": fps})
    return out


def bench_deep(n: int, models: list[str]) -> list[dict]:
    import deep as D

    device = "cuda" if D._cuda() else "cpu"
    if D._cuda():
        import torch

        device += ":" + torch.cuda.get_device_name(0)
    out = []
    for m in models:
        if m == "fasterrcnn":
            w = C.RUNS / m / "families" / "frcnn.pt"
            if not w.exists():
                continue
            _, times = D.predict_frcnn(w, C.PROCESSED / "families" / "test", limit=n)
        elif D.MODELS[m]["lib"] == "ultralytics":
            w = C.RUNS / m / "families" / "train" / "weights" / "best.pt"
            if not w.exists():
                w = C.RUNS / m / "families" / "train" / "weights" / "last.pt"
            if not w.exists():
                continue
            _, times = D.predict_ultralytics(w, C.PROCESSED / "families" / "test", limit=n)
        else:
            continue
        med, fps = _median_ms(times)
        out.append({"method": f"deep:{m}", "device": device, "ms_median": med, "fps": fps})
    return out


def main():
    ap = argparse.ArgumentParser(description="速度基准")
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--models", nargs="*", default=None)
    args = ap.parse_args()
    C.ensure_dirs()
    models = args.models or ["yolo11n", "yolov8n", "yolo11s", "yolov8s"]
    rows = []
    if (C.RESULTS / "classical.csv").exists():
        rows += bench_classical(args.n)
    rows += bench_deep(args.n, models)
    C.write_csv(C.RESULTS / "speed.csv", rows)
    for r in rows:
        print(r, flush=True)


if __name__ == "__main__":
    main()
