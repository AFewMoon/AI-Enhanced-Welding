"""detbench 公共工具：路径、长路径、清单、哈希、图像 IO。

所有脚本通过本模块拿路径，避免各写一份。
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
RAW = ROOT / "data" / "raw" / "hf-welding-defect-od" / "snapshot"
PROCESSED = ROOT / "data" / "processed" / "weld-od"
DETBENCH = ROOT / "experiments" / "detbench"
RESULTS = DETBENCH / "results"
RUNS = DETBENCH / "runs"
WEIGHTS = DETBENCH / "weights"

CLASS_NAMES = {0: "Bad Weld", 1: "Good Weld", 2: "Defect"}
CLASSES = (0, 1, 2)
SEED = 20261209
SPLITS = ("train", "valid", "test")
PROTOCOLS = ("official", "families")
ALL_PROTOCOLS = PROTOCOLS + ("random_item",)


def lp(path: str | Path) -> str:
    """Windows 长路径前缀；非 Windows 原样返回。"""
    p = os.path.abspath(str(path))
    if os.name == "nt" and not p.startswith("\\\\?\\"):
        return "\\\\?\\" + p
    return p


def ensure_dirs() -> None:
    for d in (PROCESSED, RESULTS, RUNS, WEIGHTS, DETBENCH / "configs"):
        d.mkdir(parents=True, exist_ok=True)


def listdir(path: str | Path) -> list[str]:
    return os.listdir(lp(path))


def read_text(path: str | Path) -> str:
    with open(lp(path), "r", encoding="utf-8") as f:
        return f.read()


def write_text(path: str | Path, text: str) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(lp(path), "w", encoding="utf-8", newline="\n") as f:
        f.write(text)


def read_json(path: str | Path) -> dict:
    return json.loads(read_text(path))


def write_json(path: str | Path, obj) -> None:
    write_text(path, json.dumps(obj, ensure_ascii=False, indent=2))


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(lp(path), "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def dhash(path: str | Path, size: int = 8) -> int:
    """8x8 差分感知哈希；返回 64bit。"""
    from PIL import Image

    with Image.open(lp(path)) as im:
        g = im.convert("L").resize((size + 1, size), Image.BILINEAR)
        px = list(g.getdata())
    bits = 0
    for y in range(size):
        row = y * (size + 1)
        for x in range(size):
            bits = (bits << 1) | (1 if px[row + x] > px[row + x + 1] else 0)
    return bits


def read_labels(path: str | Path) -> list[tuple[int, float, float, float, float]]:
    out = []
    for line in read_text(path).splitlines():
        p = line.split()
        if len(p) == 5:
            out.append((int(float(p[0])), *map(float, p[1:])))
    return out


def write_labels(path: str | Path, boxes: list[tuple[int, float, float, float, float]]) -> None:
    text = "".join(f"{c} {x:.6f} {y:.6f} {w:.6f} {h:.6f}\n" for c, x, y, w, h in boxes)
    write_text(path, text)


def data_yaml(protocol_dir: Path) -> str:
    """ultralytics 认的相对路径 data.yaml。"""
    names = "\n".join(f"  {k}: {v}" for k, v in CLASS_NAMES.items())
    return (
        f"path: {protocol_dir.as_posix()}\n"
        "train: train/images\n"
        "val: valid/images\n"
        "test: test/images\n"
        f"names:\n{names}\n"
    )


def read_csv(path: str | Path) -> list[dict]:
    with open(lp(path), "r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def families_map(protocol: str, split: str) -> dict[str, str]:
    """image_id（处理后短名 stem）→ 家族名。"""
    out = {}
    for r in read_csv(PROCESSED / "manifest.csv"):
        if r["protocol"] == protocol and r["split"] == split:
            out[Path(r["dst_image"]).stem] = r["family"]
    return out


def write_csv(path: str | Path, rows: list[dict], fields: list[str] | None = None) -> None:
    if not rows:
        return
    fields = fields or list(rows[0].keys())
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(lp(path), "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def die(msg: str) -> None:
    print(f"[detbench] {msg}", file=sys.stderr)
    raise SystemExit(1)
