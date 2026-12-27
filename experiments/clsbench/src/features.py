"""E4 特征提取：冻结 ImageNet 预训练 ResNet-18 的 512 维全局池化特征（RIAWELC 全部 24,407 张）。

输出 experiments/clsbench/results/features_resnet18.npz:
  X (float16, N×512), y (str 4 类: CR/PO/LP/ND), split (train/valid/test),
  stem (底片曝光 family), plate, path
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "experiments" / "leakbench" / "src"))
import adapters  # noqa: E402

OUT_DIR = HERE.parent / "results"
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def build_manifest() -> list[dict]:
    recs, _meta = adapters.riawelc_records(use_cache=True)
    rows = []
    for r in recs:
        rows.append({
            "path": r["path"],
            "split": r["split"],
            "label": r["label"],
            "stem": r["groups"]["radiograph"],
            "plate": r["groups"]["plate"],
            "id": r["id"],
        })
    return rows


class RiawelcImages(Dataset):
    def __init__(self, rows: list[dict], tf):
        self.rows = rows
        self.tf = tf

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        with Image.open(self.rows[i]["path"]) as im:
            x = self.tf(im.convert("RGB"))
        return x, i


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbone", default="resnet18", choices=["resnet18"])
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUT_DIR / f"features_{args.backbone}.npz"

    rows = build_manifest()
    print(f"manifest rows={len(rows)}", flush=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    weights = models.ResNet18_Weights.IMAGENET1K_V1
    wpath = HERE.parent / "models" / "resnet18-f37072fd.pth"
    net = models.resnet18(weights=None)
    net.load_state_dict(torch.load(wpath, map_location="cpu", weights_only=True))
    net.fc = nn.Identity()
    net = net.to(device).eval()

    tf = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
    ds = RiawelcImages(rows, tf)
    dl = DataLoader(ds, batch_size=args.batch_size, shuffle=False,
                    num_workers=args.workers, pin_memory=True)
    feats = np.zeros((len(rows), 512), dtype=np.float32)
    t0 = time.time()
    with torch.no_grad():
        for bi, (xb, idx) in enumerate(dl):
            xb = xb.to(device, non_blocking=True)
            f = net(xb).float().cpu().numpy()
            feats[idx.numpy()] = f
            if (bi + 1) % 25 == 0 or (bi + 1) == len(dl):
                done = min(len(rows), (bi + 1) * args.batch_size)
                print(f"  batch {bi+1}/{len(dl)} images={done} {time.time()-t0:.0f}s", flush=True)
    np.savez_compressed(
        out_path,
        X=feats.astype(np.float16),
        y=np.array([r["label"] for r in rows]),
        split=np.array([r["split"] for r in rows]),
        stem=np.array([r["stem"] for r in rows]),
        plate=np.array([r["plate"] for r in rows]),
        id=np.array([r["id"] for r in rows]),
    )
    meta = {
        "backbone": args.backbone,
        "weights": str(weights),
        "transform": "RGB, Resize(224,224) bilinear, ToTensor, ImageNet normalize",
        "dim": 512,
        "n": len(rows),
        "device": str(device),
        "seconds": round(time.time() - t0, 1),
        "label_counts": {k: int(sum(r["label"] == k for r in rows)) for k in sorted({r["label"] for r in rows})},
        "split_counts": {k: int(sum(r["split"] == k for r in rows)) for k in ("train", "valid", "test")},
    }
    (OUT_DIR / f"features_{args.backbone}_meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print("wrote", out_path, meta["seconds"], "s", flush=True)


if __name__ == "__main__":
    main()