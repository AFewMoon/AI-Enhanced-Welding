"""深度学习检测基线：YOLO11n/s、YOLOv8n/s、RT-DETR-L、Faster R-CNN (ViT? 不用)。

官方与家族两套划分各训练一次；训练日志目录 runs/<model>/<protocol>。
预测在 test 上冻结，val 上报告 mAP50（与经典基线同评估口径）。
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import common as C
import eval as E


def _patch_threadpool():
    """本机沙箱环境禁止匿名管道：把 multiprocessing.ThreadPool 换成串行实现。"""
    import multiprocessing.pool as mp

    class SerialPool:
        def __init__(self, *a, **k):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def map(self, func=None, iterable=None, chunksize=None):
            return [func(x) for x in iterable]

        def imap(self, func=None, iterable=None, chunksize=None):
            for x in iterable:
                yield func(x)

        def imap_unordered(self, func=None, iterable=None, chunksize=None):
            for x in iterable:
                yield func(x)

        def close(self):
            pass

        def join(self):
            pass

    mp.ThreadPool = SerialPool


_patch_threadpool()

MODELS = {
    "yolo11n": {"lib": "ultralytics", "weights": "yolo11n.pt", "epochs": 50, "batch": 16, "imgsz": 640},
    "yolo11s": {"lib": "ultralytics", "weights": "yolo11s.pt", "epochs": 50, "batch": 8, "imgsz": 640},
    "yolov8n": {"lib": "ultralytics", "weights": "yolov8n.pt", "epochs": 50, "batch": 16, "imgsz": 640},
    "yolov8s": {"lib": "ultralytics", "weights": "yolov8s.pt", "epochs": 50, "batch": 8, "imgsz": 640},
    "rtdetr_l": {"lib": "ultralytics", "weights": "rtdetr-l.pt", "epochs": 50, "batch": 4, "imgsz": 640},
    "fasterrcnn": {"lib": "torchvision", "weights": "resnet50_fpn_v2", "epochs": 30, "batch": 4, "imgsz": 640},
}

IMG_EXTS = (".jpg", ".jpeg", ".png")


def seed_value(seed: int) -> int:
    """seed 0 = 原始 run（训练种子 C.SEED）；seed >= 1 用字面种子值。"""
    return C.SEED if seed == 0 else int(seed)


def run_root(name: str, protocol: str, seed: int = 0) -> Path:
    """seed 0 沿用原目录 runs/<model>/<protocol>；其余在下面建 s<seed>/。"""
    base = C.RUNS / name / protocol
    return base if seed == 0 else base / f"s{seed}"


def seed_all(seed: int) -> None:
    import random

    import numpy as np
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ---------------- ultralytics ----------------
def train_ultralytics(name: str, protocol: str, seed: int = 0) -> Path:
    from ultralytics import YOLO

    cfg = MODELS[name]
    workdir = run_root(name, protocol, seed)
    workdir.mkdir(parents=True, exist_ok=True)
    w = C.DETBENCH / cfg["weights"]
    model = YOLO(str(w) if w.exists() else cfg["weights"])
    t0 = time.perf_counter()
    model.train(
        data=str(C.PROCESSED / protocol / "data.yaml"),
        epochs=cfg["epochs"],
        imgsz=cfg["imgsz"],
        batch=cfg["batch"],
        device=0 if _cuda() else "cpu",
        workers=0,
        project=str(workdir),
        name="train",
        exist_ok=True,
        seed=seed_value(seed),
        deterministic=False,
        plots=False,
        verbose=False,
        val=True,
    )
    elapsed = time.perf_counter() - t0
    best = workdir / "train" / "weights" / "best.pt"
    if not best.exists():
        best = workdir / "train" / "weights" / "last.pt"
    C.write_json(workdir / "train_meta.json", {"model": name, "protocol": protocol, "seed": seed,
                                               "seed_value": seed_value(seed),
                                               "epochs": cfg["epochs"], "seconds": round(elapsed, 1)})
    return best


def predict_ultralytics(weights: Path, split_dir: Path, conf=0.001, iou=0.5, imgsz=640, limit=None, max_det=100):
    from ultralytics import YOLO

    model = YOLO(str(weights))
    device = 0 if _cuda() else "cpu"
    names = sorted(n for n in C.listdir(split_dir / "images") if n.lower().endswith(IMG_EXTS))
    if limit:
        names = names[:limit]
    preds, times = {}, []
    import torch as _t

    for n in names:
        if _cuda():
            _t.cuda.synchronize()
        t0 = time.perf_counter()
        r = model.predict(str(split_dir / "images" / n), imgsz=imgsz, conf=conf, iou=iou,
                          device=device, verbose=False, max_det=max_det)[0]
        if _cuda():
            _t.cuda.synchronize()
        times.append((time.perf_counter() - t0) * 1000)
        boxes = []
        if r.boxes is not None:
            for b in r.boxes:
                cls = int(b.cls.item())
                if cls != 2:
                    continue
                x1, y1, x2, y2 = (float(v) for v in b.xyxy[0].tolist())
                boxes.append([2, float(b.conf.item()), x1, y1, x2, y2])
        preds[Path(n).stem] = boxes
    return preds, times


# ---------------- torchvision Faster R-CNN ----------------
class YoloDataset:
    """读取处理后 (640×640) 图像/标注，返回 torchvision 检测格式。"""

    def __init__(self, root: Path, split: str):
        import torch
        from PIL import Image

        self.Image = Image
        self.torch = torch
        self.idir = root / split / "images"
        self.ldir = root / split / "labels"
        self.names = sorted(n for n in C.listdir(self.idir) if n.lower().endswith(IMG_EXTS))

    def __len__(self):
        return len(self.names)

    def __getitem__(self, i):
        import numpy as np
        from torchvision.transforms import functional as TF

        n = self.names[i]
        with self.Image.open(C.lp(self.idir / n)) as im:
            img = TF.to_tensor(im.convert("RGB"))
        boxes, labels = [], []
        for line in C.read_text(self.ldir / f"{Path(n).stem}.txt").splitlines():
            p = line.split()
            if len(p) != 5:
                continue
            c, x, y, w, h = int(float(p[0])), *map(float, p[1:])
            boxes.append([(x - w / 2) * 640, (y - h / 2) * 640, (x + w / 2) * 640, (y + h / 2) * 640])
            labels.append(c + 1)
        t = self.torch
        target = {
            "boxes": t.tensor(boxes, dtype=t.float32) if boxes else t.zeros((0, 4)),
            "labels": t.tensor(labels, dtype=t.int64) if labels else t.zeros((0,), dtype=t.int64),
        }
        return img, target


def collate(batch):
    import torch

    return torch.stack([b[0] for b in batch]), [b[1] for b in batch]


def build_frcnn():
    from torchvision.models.detection import (
        FasterRCNN_ResNet50_FPN_V2_Weights,
        fasterrcnn_resnet50_fpn_v2,
    )
    from torchvision.models.detection.faster_rcnn import FastRCNNPredictor

    model = fasterrcnn_resnet50_fpn_v2(weights=FasterRCNN_ResNet50_FPN_V2_Weights.DEFAULT)
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, 4)  # 背景 + 3 类
    return model


def train_frcnn(protocol: str) -> Path:
    import torch
    from torch.utils.data import DataLoader

    cfg = MODELS["fasterrcnn"]
    workdir = C.RUNS / "fasterrcnn" / protocol
    workdir.mkdir(parents=True, exist_ok=True)
    root = C.PROCESSED / protocol
    ds = YoloDataset(root, "train")
    dl = DataLoader(ds, batch_size=cfg["batch"], shuffle=True, num_workers=0, collate_fn=collate)
    model = build_frcnn()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.SGD(params, lr=0.005, momentum=0.9, weight_decay=5e-4)
    sched = torch.optim.lr_scheduler.StepLR(opt, step_size=10, gamma=0.5)
    t0 = time.perf_counter()
    model.train()
    for epoch in range(cfg["epochs"]):
        for imgs, targets in dl:
            imgs = [x.to(device) for x in imgs]
            targets = [{k: v.to(device) for k, v in t.items()} for t in targets]
            loss_dict = model(imgs, targets)
            loss = sum(loss_dict.values())
            opt.zero_grad()
            loss.backward()
            opt.step()
        sched.step()
        print(f"frcnn {protocol} epoch {epoch + 1}/{cfg['epochs']} loss={float(loss):.4f}", flush=True)
    elapsed = time.perf_counter() - t0
    out = workdir / "frcnn.pt"
    torch.save(model.state_dict(), out)
    C.write_json(workdir / "train_meta.json", {"model": "fasterrcnn", "protocol": protocol,
                                                "epochs": cfg["epochs"], "seconds": round(elapsed, 1)})
    return out


def predict_frcnn(weights: Path, split_dir: Path, conf=0.001, limit=None):
    import torch
    from PIL import Image

    from torchvision.transforms import functional as TF

    model = build_frcnn()
    model.load_state_dict(torch.load(str(weights), map_location="cpu", weights_only=True))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device).eval()
    names = sorted(n for n in C.listdir(split_dir / "images") if n.lower().endswith(IMG_EXTS))
    if limit:
        names = names[:limit]
    preds, times = {}, []
    with torch.no_grad():
        for n in names:
            if _cuda():
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            with Image.open(C.lp(split_dir / "images" / n)) as im:
                img = TF.to_tensor(im.convert("RGB")).to(device)
            out = model([img])[0]
            if _cuda():
                torch.cuda.synchronize()
            times.append((time.perf_counter() - t0) * 1000)
            boxes = []
            for box, lab, sc in zip(out["boxes"].tolist(), out["labels"].tolist(), out["scores"].tolist()):
                if lab != 3 or sc < conf:  # 3 = Defect（0 背景 + 原 0/1/2 → 1/2/3）
                    continue
                boxes.append([2, float(sc)] + [float(v) for v in box])
            preds[Path(n).stem] = sorted(boxes, key=lambda x: -x[1])[:max_det]
    return preds, times


# ---------------- 统一训练/评估 ----------------
def _cuda() -> bool:
    import torch

    return torch.cuda.is_available()


def run_one(name: str, protocol: str, train: bool = True, seed: int = 0) -> dict:
    from classical import load_gts

    seed_all(seed_value(seed))
    root = C.PROCESSED / protocol
    val_gts, _ = load_gts(root / "valid" / "images", root / "valid" / "labels")
    test_gts, _ = load_gts(root / "test" / "images", root / "test" / "labels")
    cfg = MODELS[name]
    t0 = time.perf_counter()
    rdir = run_root(name, protocol, seed)
    if cfg["lib"] == "ultralytics":
        weights = train_ultralytics(name, protocol, seed) if train else rdir / "train" / "weights" / "best.pt"
        val_preds, _ = predict_ultralytics(weights, root / "valid")
        preds, times = predict_ultralytics(weights, root / "test")
    else:
        if seed != 0:
            raise SystemExit("multi-seed 目前只实现于 ultralytics 模型（YOLO 四个）")
        weights = train_frcnn(protocol) if train else C.RUNS / name / protocol / "frcnn.pt"
        val_preds, _ = predict_frcnn(weights, root / "valid")
        preds, times = predict_frcnn(weights, root / "test")
    val_res = E.evaluate(val_preds, val_gts, classes=(2,))
    res = E.evaluate(preds, test_gts, classes=(2,))
    conf, prf = E.best_conf(preds, test_gts, classes=(2,))
    fams = C.families_map(protocol, "test")
    print(protocol, name, f"seed={seed}", 'predict done, evaluating...', flush=True)
    boot = E.bootstrap_map(preds, test_gts, fams, reps=200, seed=C.SEED + seed, classes=(2,))
    meta_p = rdir / "train_meta.json"
    meta = C.read_json(meta_p) if meta_p.exists() else {}
    row = {
        "protocol": protocol,
        "model": name,
        "seed": int(seed),
        "seed_value": int(seed_value(seed)),
        "epochs": int(meta.get("epochs", cfg["epochs"])),
        "val_map50": round(val_res["mAP50"], 4),
        "val_defect_ap50": round(val_res["per_class"][2]["ap50"], 4),
        "test_map50": round(res["mAP50"], 4),
        "test_map50_95": round(res["mAP50_95"], 4),
        "defect_ap50": round(res["per_class"][2]["ap50"], 4),
        "defect_ap50_95": round(res["per_class"][2]["ap50_95"], 4),
        "precision": round(prf["precision"], 4),
        "recall": round(prf["recall"], 4),
        "f1": round(prf["f1"], 4),
        "conf": conf,
        "ms_median": round(sorted(times)[len(times) // 2], 2),
        "fps": round(1000.0 / float(sorted(times)[len(times) // 2]), 1),
        "defect_ap50_ci_lo": round(boot["mAP50_ci"][0], 4),
        "defect_ap50_ci_hi": round(boot["mAP50_ci"][1], 4),
        "seconds_total": round(time.perf_counter() - t0, 1),
    }
    (C.RESULTS / "predictions" / protocol).mkdir(parents=True, exist_ok=True)
    pred_name = f"{name}.json" if seed == 0 else f"{name}__s{seed}.json"
    C.write_json(C.RESULTS / "predictions" / protocol / pred_name, preds)
    print(protocol, row, flush=True)
    return row


def main():
    ap = argparse.ArgumentParser(description="深度学习检测基线")
    ap.add_argument("--models", nargs="*", default=list(MODELS), choices=list(MODELS))
    ap.add_argument("--protocol", choices=C.ALL_PROTOCOLS + ("both",), default="both")
    ap.add_argument("--seeds", default="0", help="逗号分隔的 seed 编号；0=原始 run，1..=新种子")
    ap.add_argument("--no-train", action="store_true", help="复用已有权重")
    ap.add_argument("--resume", action="store_true",
                    help="跳过 deep.csv 中已完成的 (protocol, model, seed)，只训练缺失的")
    ap.add_argument("--epochs", type=int, default=0, help="覆盖训练轮数（0 = 用默认）")
    ap.add_argument("--rows", type=Path, default=C.RESULTS / "deep.csv")
    args = ap.parse_args()
    if args.epochs:
        for m in args.models:
            MODELS[m]["epochs"] = args.epochs
    C.ensure_dirs()
    seeds = [int(s) for s in args.seeds.split(",") if s.strip() != ""]
    protos = C.PROTOCOLS if args.protocol == "both" else (args.protocol,)
    rows = C.read_csv(args.rows) if args.rows.exists() else []
    for r in rows:
        r.setdefault("seed", "0")
        r.setdefault("seed_value", str(C.SEED))
    done = {(r["protocol"], r["model"], int(r["seed"])) for r in rows}
    for p in protos:
        for m in args.models:
            for seed in seeds:
                if (p, m, seed) in done and (args.no_train or args.resume):
                    continue
                rows.append(run_one(m, p, train=not args.no_train, seed=seed))
                fields: list[str] = []
                for r in rows:
                    for k in r:
                        if k not in fields:
                            fields.append(k)
                C.write_csv(args.rows, rows, fields)
    print(f"写入 {args.rows}")


if __name__ == "__main__":
    main()
