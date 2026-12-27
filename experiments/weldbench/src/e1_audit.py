"""E1 数据体检：划分清单、类别分布、家族泄漏、dHash 近重复。

产物：results/e1.json
    counts            每划分的图像数 / 标签数 / 框数（含 3 类分项）
    families          每划分的家族数与跨划分重叠
    leak_images       每划分中「家族出现在 train」的图像比例
    dhash             每划分最小汉明距离分布（train 为参照集）
"""
from __future__ import annotations

import json

import numpy as np

import common as C


def split_counts() -> dict:
    out = {}
    for split in C.SPLITS:
        names = C.list_images(split)
        boxes_per_class = np.zeros(len(C.CLASS_NAMES), dtype=int)
        missing = 0
        images_with_boxes = 0
        for name in names:
            boxes = C.read_yolo(split, name)
            if boxes is None:
                missing += 1
                continue
            if boxes:
                images_with_boxes += 1
            for box in boxes:
                boxes_per_class[box[0]] += 1
        out[split] = {
            "images": len(names),
            "labels_missing": missing,
            "images_with_boxes": images_with_boxes,
            "boxes_total": int(boxes_per_class.sum()),
            "boxes_per_class": {
                C.CLASS_NAMES[i]: int(boxes_per_class[i]) for i in range(len(C.CLASS_NAMES))
            },
        }
    return out


def families_and_leak() -> dict:
    fam = {split: [C.family(name) for name in C.list_images(split)] for split in C.SPLITS}
    train = set(fam["train"])
    out = {"family_counts": {split: len(set(fam[split])) for split in C.SPLITS}}
    for split in ("valid", "test"):
        names = C.list_images(split)
        fams = fam[split]
        leaked_images = [n for n, f in zip(names, fams) if f in train]
        out[split] = {
            "families": len(set(fams)),
            "families_in_train": len(set(fams) & train),
            "family_leak_rate": round(len(set(fams) & train) / len(set(fams)), 4),
            "images": len(names),
            "images_leaked": len(leaked_images),
            "image_leak_rate": round(len(leaked_images) / len(names), 4),
            "examples": sorted(set(fams) & train)[:5],
        }
    return out


def dhash_stats() -> dict:
    hashes, names = {}, {}
    for split in C.SPLITS:
        names[split] = C.list_images(split)
        hashes[split] = np.array(
            [C.dhash(C.load_pil(C.image_path(split, n))) for n in names[split]], dtype=np.uint64
        )
    out = {}
    for split in ("valid", "test"):
        dist = C.hamming(hashes[split], hashes["train"])
        nearest = dist.min(axis=1)
        out[split] = {
            "images": len(nearest),
            "share_le_8": round(float((nearest <= 8).mean()), 4),
            "share_le_10": round(float((nearest <= 10).mean()), 4),
            "median_nearest": int(np.median(nearest)),
        }
    return out


def main() -> None:
    C.ensure_dirs()
    payload = {
        "dataset": "hf-welding-defect-od/snapshot",
        "class_names": list(C.CLASS_NAMES),
        "counts": split_counts(),
        "families": families_and_leak(),
        "dhash": dhash_stats(),
    }
    (C.RESULTS / "e1.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
