"""weldbench 共享工具：Windows 长路径、YOLO 标签、家族名、缩略图、dHash。

数据：data/raw/hf-welding-defect-od/snapshot（2,028 张 640x640 焊缝图，YOLO 3 类）
本模块只依赖 numpy + Pillow，不引入 sklearn / cv2 / torch。
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[3]
SNAPSHOT = ROOT / "data" / "raw" / "hf-welding-defect-od" / "snapshot"
RESULTS = ROOT / "experiments" / "weldbench" / "results"
FIGURES = ROOT / "experiments" / "weldbench" / "figures"

SPLITS = ("train", "valid", "test")
CLASS_NAMES = ("Bad Weld", "Good Weld", "Defect")
IMAGE_EXTS = (".jpg", ".jpeg", ".png")


def lp(path: os.PathLike | str) -> str:
    """Windows 超长路径加 \\\\?\\ 前缀；其它平台原样返回。

    踩过的坑：不加前缀时 151 个标签文件会被误报「缺失」，其实路径超过了 260 字符。
    """
    text = os.fspath(path)
    if os.name != "nt":
        return text
    absolute = os.path.abspath(text)
    if absolute.startswith("\\\\?\\"):
        return absolute
    return "\\\\?\\" + absolute


def list_images(split: str) -> list[str]:
    directory = SNAPSHOT / split / "images"
    return sorted(
        name for name in os.listdir(lp(directory)) if name.lower().endswith(IMAGE_EXTS)
    )


def image_path(split: str, name: str) -> Path:
    return SNAPSHOT / split / "images" / name


def label_path(split: str, image_name: str) -> Path:
    stem = os.path.splitext(image_name)[0]
    return SNAPSHOT / split / "labels" / (stem + ".txt")


def family(image_name: str) -> str:
    """同源家族：去掉 `.rf.<hash>` 后缀后，取前两段 `_` 分隔的标识。

    例：`02fd0af7-51ab46bb-c13_jpg.rf.<hash>.jpg` -> `02fd0af7-51ab46bb-c13_jpg`
        `crack-welding-images_11_jpeg_jpg.rf.<hash>.jpg` -> `crack-welding-images_11`
    同源图（同一张原图的不同格式/增强版本）常常只差后缀，因此会落进同族。
    """
    stem = os.path.splitext(image_name)[0]
    base = stem.split(".rf.")[0]
    return "_".join(base.split("_")[:2])


def read_yolo(split: str, image_name: str) -> list[tuple[int, float, float, float, float]] | None:
    """读 YOLO 标签；文件不存在返回 None，空文件返回空列表。"""
    path = label_path(split, image_name)
    try:
        raw = open(lp(path), encoding="utf-8", errors="replace").read()
    except FileNotFoundError:
        return None
    boxes = []
    for line in raw.splitlines():
        parts = line.split()
        if len(parts) != 5:
            continue
        cls, cx, cy, w, h = int(float(parts[0])), *(float(v) for v in parts[1:])
        boxes.append((cls, cx, cy, w, h))
    return boxes


def image_label(boxes: list[tuple[int, float, float, float, float]]) -> int | None:
    """图像级标签 = 该图框数最多的类别（并列取编号小的）；无框返回 None。"""
    if not boxes:
        return None
    counts = np.bincount([box[0] for box in boxes], minlength=len(CLASS_NAMES))
    return int(np.argmax(counts))


def load_gray(path: os.PathLike | str, size: int = 64) -> np.ndarray:
    """读成 size×size 的 float32 灰度，归一化到 [0,1]。"""
    with Image.open(lp(path)) as image:
        gray = image.convert("L").resize((size, size), Image.BILINEAR)
        return np.asarray(gray, dtype=np.float32) / 255.0


def load_pil(path: os.PathLike | str) -> Image.Image:
    with Image.open(lp(path)) as image:
        return image.convert("RGB")


def dhash(image: Image.Image, size: int = 8) -> int:
    """64 位差分哈希（水平相邻像素比较），用于估计近重复。"""
    gray = image.convert("L").resize((size + 1, size), Image.BILINEAR)
    pixels = np.asarray(gray, dtype=np.int16)
    bits = (pixels[:, 1:] > pixels[:, :-1]).ravel()
    value = 0
    for bit in bits:
        value = (value << 1) | int(bit)
    return value


def hamming(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """两个 uint64 数组两两之间的汉明距离（a 长度 m，b 长度 n -> m×n）。"""
    xor = np.bitwise_xor(a[:, None], b[None, :])
    dist = np.zeros(xor.shape, dtype=np.int16)
    for shift in range(64):
        dist += ((xor >> np.uint64(shift)) & np.uint64(1)).astype(np.int16)
    return dist


def ensure_dirs() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)
