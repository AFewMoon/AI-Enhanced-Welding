"""数据集适配器：把各数据集整理成 leakbench 的 records。"""
from __future__ import annotations

import io
import os
import re
import zipfile
from pathlib import Path

from PIL import Image

import core as K

ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT / "data" / "raw"

IMG_EXTS = (".jpg", ".jpeg", ".png")


# ---------------------------------------------------------------- HF OD
def _family_fine(name: str) -> str:
    stem = os.path.splitext(name)[0].split(".rf.")[0]
    prev = None
    while prev != stem:
        prev = stem
        stem = re.sub(r"_(jpg|jpeg|png)$", "", stem, flags=re.I)
    return stem


def _family_coarse(name: str) -> str:
    base = os.path.splitext(name)[0].split(".rf.")[0]
    return "_".join(base.split("_")[:2])


def hf_od_records() -> tuple[list[dict], dict]:
    snap = DATA / "hf-welding-defect-od" / "snapshot"
    records = []
    for split in ("train", "valid", "test"):
        idir = snap / split / "images"
        for name in sorted(n for n in os.listdir(K.lp(idir)) if n.lower().endswith(IMG_EXTS)):
            path = idir / name
            records.append({
                "id": f"{split}/{name}",
                "split": split,
                "path": str(path),
                "sha": K.sha256_file(path),
                "dhash": K.dhash_file(path),
                "groups": {"family_fine": _family_fine(name),
                           "family_coarse": _family_coarse(name)},
                "label": None,
            })
    meta = {
        "title": "HF welding-defect-od (YOLO 3-class detection)",
        "source": "data/raw/hf-welding-defect-od/snapshot",
        "license": "CC0-1.0",
        "official_splits": "train 1619 / valid 283 / test 126",
    }
    return records, meta


def audit_hf_od() -> dict:
    records, meta = hf_od_records()
    out = K.audit_records(records, "hf-welding-defect-od", main_family="family_fine", meta=meta)
    return out


# ---------------------------------------------------------------- weld-surface-defect (zip, test only)
def _ws_fine(name: str) -> str:
    stem = os.path.splitext(name)[0].split(".rf.")[0]
    prev = None
    while prev != stem:
        prev = stem
        stem = re.sub(r"_(jpg|jpeg|png)$", "", stem, flags=re.I)
    return stem


def _ws_coarse(name: str) -> str:
    base = _ws_fine(name)
    parts = base.split("_")
    if not parts:
        return base
    if parts[0].upper() == "IMG" and len(parts) > 1:
        return "_".join(parts[:2])
    return parts[0]


def weld_surface_records() -> tuple[list[dict], dict]:
    zp = DATA / "weld-surface-defect-yolo" / "Final_Dataset_YOLO_Test.zip"
    records = []
    with zipfile.ZipFile(zp) as z:
        members = [m for m in z.namelist()
                   if "/images/" in m and m.lower().endswith(IMG_EXTS) and "__MACOSX" not in m]
        for m in sorted(members):
            name = os.path.basename(m)
            data = z.read(m)
            with Image.open(io.BytesIO(data)) as im:
                dh = K.dhash_pil(im)
                wh = im.size
            records.append({
                "id": name,
                "split": "test",
                "path": f"{zp.name}:{m}",
                "sha": K.sha256_bytes(data),
                "dhash": dh,
                "groups": {"family_fine": _ws_fine(name), "family_coarse": _ws_coarse(name)},
                "label": None,
                "size": list(wh),
            })
    meta = {
        "title": "Weld Surface Defect Detection Dataset (YOLO; Roboflow test export)",
        "source": "data/raw/weld-surface-defect-yolo/Final_Dataset_YOLO_Test.zip",
        "license": "CC-BY-4.0 (Zenodo 17402019)",
        "official_splits": "single split only (test); no train/valid released -> no cross-split leakage computable",
    }
    return records, meta


def audit_weld_surface() -> dict:
    records, meta = weld_surface_records()
    out = K.audit_records(records, "weld-surface-defect-yolo", main_family="family_fine", meta=meta)
    return out


# ---------------------------------------------------------------- RIAWELC (radiographic, 4-class)
RIAWELC_DIR = DATA / "riawelc" / "extracted" / "DB - Copy"
RIAWELC_SPLITS = {"training": "train", "validation": "valid", "testing": "test"}
RIAWELC_CLASSES = {"Difetto1": "CR", "Difetto2": "PO", "Difetto4": "LP", "NoDifetto": "ND"}
_RIAWELC_STEM = re.compile(r"^(?P<img>.+?)_A\d+_S\d+", re.I)


def riawelc_families(name: str) -> dict:
    """radiograph = 同一张射线底片曝光（如 RRT-12R_Img1），plate = 同一试板（RRT-12R）。"""
    m = _RIAWELC_STEM.match(name)
    img = m.group("img") if m else os.path.splitext(name)[0]
    plate = re.sub(r"_Img\d+.*$", "", img)
    return {"radiograph": img, "plate": plate}


def riawelc_records(use_cache: bool = True) -> tuple[list[dict], dict]:
    """扫描解包后的 RIAWELC（24,407 张 224x224 PNG）；哈希结果缓存到 results/riawelc/file_hashes.json。"""
    import json

    cache_path = Path(__file__).resolve().parents[1] / "results" / "riawelc" / "file_hashes.json"
    cache = {}
    if use_cache and cache_path.exists():
        try:
            cache = json.loads(cache_path.read_text(encoding="utf-8"))
        except Exception:
            cache = {}
    records = []
    dirty = False
    for folder, split in RIAWELC_SPLITS.items():
        sdir = RIAWELC_DIR / folder
        for cls_dir in sorted(p for p in sdir.iterdir() if p.is_dir()):
            cls = RIAWELC_CLASSES.get(cls_dir.name, cls_dir.name)
            for p in sorted(cls_dir.iterdir()):
                if p.suffix.lower() not in IMG_EXTS:
                    continue
                key = f"{folder}/{cls_dir.name}/{p.name}"
                hit = cache.get(key)
                if hit and hit.get("size") == p.stat().st_size:
                    sha, dh = hit["sha"], int(hit["dhash"])
                else:
                    sha, dh = K.sha256_file(p), K.dhash_file(p)
                    cache[key] = {"sha": sha, "dhash": str(dh), "size": p.stat().st_size}
                    dirty = True
                records.append({
                    "id": key,
                    "split": split,
                    "path": str(p),
                    "sha": sha,
                    "dhash": dh,
                    "groups": riawelc_families(p.name),
                    "label": cls,
                })
    if dirty:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(json.dumps(cache, ensure_ascii=False), encoding="utf-8")
    meta = {
        "title": "RIAWELC — Radiographic Images for Automatic Weld Defects Classification (4-class)",
        "source": "data/raw/riawelc/extracted (GitHub stefyste/RIAWELC, 19-part RAR)",
        "license": "freely released (repo has no LICENSE file; do not redistribute images)",
        "official_splits": "train 15,863 / valid 6,101 / test 2,443; classes CR/PO/LP/ND = Difetto1/Difetto2/Difetto4/NoDifetto",
        "label_map": RIAWELC_CLASSES,
        "family_note": "radiograph = 同一底片曝光（文件名 _A.._S.. 之前的前缀）；plate = 去掉 _Img 编号后的试板",
    }
    return records, meta


def audit_riawelc() -> dict:
    records, meta = riawelc_records()
    out = K.audit_records(records, "riawelc", main_family="radiograph", meta=meta)
    return out