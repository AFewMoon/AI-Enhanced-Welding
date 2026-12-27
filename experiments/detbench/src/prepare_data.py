"""生成两套处理后数据：official（原划分）与 families（家族干净划分）。

关键点：
- 源数据有 22 个文件绝对路径 >=260 字符，必须用 \\?\ 前缀读；落盘一律短名。
- 家族 = Roboflow 文件名去掉 .rf.<hash> 与结尾 _jpg/_jpeg/_png；同族同进同出。
- 干净划分前用 sha256（字节重复）+ dHash（近重复）并查集合并，防跨族泄漏。
- 只读 data/raw，所有产物写 data/processed/weld-od。
"""
from __future__ import annotations

import argparse
import random
import re
import shutil
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

import common as C
from common import lp

IMG_EXT = (".jpg", ".jpeg", ".png")
SEED = 20261209
FRACS = {"train": 0.80, "valid": 0.10, "test": 0.10}


def family_of(name: str) -> str:
    stem = name.rsplit(".", 1)[0].split(".rf.")[0]
    prev = None
    while prev != stem:
        prev = stem
        stem = re.sub(r"_(jpg|jpeg|png)$", "", stem, flags=re.I)
    return stem


class UF:
    def __init__(self, n):
        self.p = list(range(n))
        self.sz = [1] * n

    def find(self, a):
        p = self.p
        while p[a] != a:
            p[a] = p[p[a]]
            a = p[a]
        return a

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return
        if self.sz[ra] < self.sz[rb]:
            ra, rb = rb, ra
        self.p[rb] = ra
        self.sz[ra] += self.sz[rb]


def scan_raw() -> list[dict]:
    recs = []
    for split in C.SPLITS:
        idir = C.RAW / split / "images"
        ldir = C.RAW / split / "labels"
        labels = {n.rsplit(".", 1)[0] for n in C.listdir(ldir) if n.endswith(".txt")}
        names = sorted(n for n in C.listdir(idir) if n.lower().endswith(IMG_EXT))
        for n in names:
            stem = n.rsplit(".", 1)[0]
            if stem not in labels:
                C.die(f"缺标注：{idir / n}")
            src_img = idir / n
            src_lab = ldir / f"{stem}.txt"
            recs.append(
                {
                    "raw_split": split,
                    "family": family_of(n),
                    "src_image": str(src_img),
                    "src_label": str(src_lab),
                    "name": n,
                }
            )
    return recs


def annotate(recs: list[dict]) -> None:
    for i, r in enumerate(recs):
        r["key"] = i
        r["sha"] = C.sha256_file(r["src_image"])
        r["dh"] = C.dhash(r["src_image"])
        boxes = C.read_labels(r["src_label"])
        r["n_boxes"] = len(boxes)
        r["counts"] = Counter(c for c, *_ in boxes)
        if not boxes:
            C.die(f"空标注：{r['src_label']}")


def union_duplicates(recs: list[dict]) -> dict:
    uf = UF(len(recs))
    # 同族必须同进同出：先把同一 family 的所有样本并起来
    by_fam = defaultdict(list)
    for r in recs:
        by_fam[r["family"]].append(r["key"])
    for keys in by_fam.values():
        for k in keys[1:]:
            uf.union(keys[0], k)

    by_sha = defaultdict(list)
    for r in recs:
        by_sha[r["sha"]].append(r["key"])
    for keys in by_sha.values():
        for k in keys[1:]:
            uf.union(keys[0], k)

    # dHash 近重复：只跨族比较，Hamming <= 6
    n = len(recs)
    hashes = np.array([r["dh"] for r in recs], dtype=np.uint64)
    fams = [r["family"] for r in recs]
    near_pairs = 0
    for i in range(n):
        diffs = np.bitwise_count(hashes[i] ^ hashes[i + 1 :])
        js = np.flatnonzero(diffs <= 6) + i + 1
        for j in js.tolist():
            if fams[i] != fams[j]:
                near_pairs += 1
                uf.union(i, j)
    groups = defaultdict(list)
    for r in recs:
        groups[uf.find(r["key"])].append(r)
    exact_dups = sum(1 for keys in by_sha.values() if len(keys) > 1)
    return {"groups": groups, "near_pairs": near_pairs, "exact_groups": exact_dups}


def split_groups(groups: dict, seed: int) -> dict[str, list[dict]]:
    """按组（家族/重复组）80/10/10，按主导类别与类别框数贪心配平。"""
    glist = []
    for g in groups.values():
        counts = Counter()
        for r in g:
            counts.update(r["counts"])
        dom = max(counts.items(), key=lambda kv: (kv[1], -kv[0]))[0] if counts else 0
        glist.append({"recs": g, "counts": counts, "dom": dom})
    glist.sort(key=lambda g: (-len(g["recs"]), g["recs"][0]["family"]))

    totals = Counter()
    for g in glist:
        totals.update(g["counts"])
    N = sum(len(g["recs"]) for g in glist)
    target = {
        s: {c: max(FRACS[s] * totals.get(c, 0), 1.0) for c in (0, 1, 2)} for s in C.SPLITS
    }
    target_img = {s: FRACS[s] * N for s in C.SPLITS}
    cap_img = {s: max(1, int(target_img[s] * 1.08)) for s in C.SPLITS}
    load = {s: Counter() for s in C.SPLITS}
    nimg = {s: 0 for s in C.SPLITS}
    assign = {s: [] for s in C.SPLITS}

    for g in glist:
        allowed = [s for s in C.SPLITS if nimg[s] + len(g["recs"]) <= cap_img[s]] or list(C.SPLITS)
        best, best_cost = None, None
        for s in allowed:
            cost = 0.0
            for c in (0, 1, 2):
                cost += ((load[s][c] + g["counts"].get(c, 0)) / target[s][c]) ** 2
            cost += 1.5 * abs((nimg[s] + len(g["recs"])) / max(target_img[s], 1.0) - 1.0)
            if best_cost is None or cost < best_cost:
                best, best_cost = s, cost
        assign[best].extend(g["recs"])
        nimg[best] += len(g["recs"])
        load[best].update(g["counts"])
    return assign


def ensure_coverage(assign: dict[str, list[dict]]) -> dict[str, list[dict]]:
    """若某划分缺类，从 train 挪一个最小且含该类的家族过去。"""
    for s in ("valid", "test"):
        for c in (0, 1, 2):
            if not any(r["counts"].get(c, 0) for r in assign[s]):
                cands = [r for r in assign["train"] if r["counts"].get(c, 0)]
                if not cands:
                    C.die(f"类别 {c} 在 train 中不存在，无法补 {s}")
                move_fam = min(cands, key=lambda r: r["n_boxes"])["family"]
                moved = [r for r in assign["train"] if r["family"] == move_fam]
                assign["train"] = [r for r in assign["train"] if r["family"] != move_fam]
                assign[s].extend(moved)
    return assign


def materialize(protocol: str, assign: dict[str, list[dict]], manifest: list[dict], force: bool) -> dict:
    pdir = C.PROCESSED / protocol
    if pdir.exists() and not force:
        C.die(f"{pdir} 已存在；加 --force 重建")
    if pdir.exists():
        shutil.rmtree(pdir)
    audit = {"splits": {}, "family_overlap": {}}
    for split in C.SPLITS:
        idir = pdir / split / "images"
        ldir = pdir / split / "labels"
        idir.mkdir(parents=True, exist_ok=True)
        ldir.mkdir(parents=True, exist_ok=True)
        recs = sorted(assign[split], key=lambda r: (r["family"], r["name"]))
        for i, r in enumerate(recs):
            stem = f"{protocol}_{split}_{i:05d}"
            dst_img = idir / f"{stem}.jpg"
            dst_lab = ldir / f"{stem}.txt"
            try:
                import os

                os.link(lp(r["src_image"]), lp(dst_img))
            except Exception:
                shutil.copy2(lp(r["src_image"]), lp(dst_img))
            shutil.copy2(lp(r["src_label"]), lp(dst_lab))
            manifest.append(
                {
                    "uid": stem,
                    "protocol": protocol,
                    "split": split,
                    "family": r["family"],
                    "src_image": r["src_image"],
                    "src_label": r["src_label"],
                    "dst_image": str(dst_img),
                    "dst_label": str(dst_lab),
                    "sha256": r["sha"],
                    "n_boxes": r["n_boxes"],
                    "n_bad": r["counts"].get(0, 0),
                    "n_good": r["counts"].get(1, 0),
                    "n_defect": r["counts"].get(2, 0),
                }
            )
            # 校验可读 + 尺寸
            with Image.open(lp(dst_img)) as im:
                if im.size != (640, 640):
                    C.die(f"尺寸异常 {dst_img}: {im.size}")
        fams = {r["family"] for r in recs}
        audit["splits"][split] = {
            "n_images": len(recs),
            "n_families": len(fams),
            "boxes": {C.CLASS_NAMES[c]: sum(r["counts"].get(c, 0) for r in recs) for c in (0, 1, 2)},
        }
        audit.setdefault("_fams", {})[split] = fams
    fs = audit.pop("_fams")
    for a, b in (("train", "valid"), ("train", "test"), ("valid", "test")):
        audit["family_overlap"][f"{a}&{b}"] = len(fs[a] & fs[b])
    C.write_text(pdir / "data.yaml", C.data_yaml(pdir))
    return audit


def main() -> None:
    ap = argparse.ArgumentParser(description="生成 official / families 两套 detbench 数据")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    C.ensure_dirs()

    recs = scan_raw()
    print(f"扫描 {len(recs)} 图", flush=True)
    annotate(recs)
    dup = union_duplicates(recs)
    groups = dup["groups"]
    print(f"重复组 {len(groups)}（近重复对 {dup['near_pairs']}）", flush=True)

    official = defaultdict(list)
    for r in recs:
        official[r["raw_split"]].append(r)
    clean = ensure_coverage(split_groups(groups, SEED))

    manifest: list[dict] = []
    audit = {
        "raw": {
            "n_images": len(recs),
            "splits": {s: sum(1 for r in recs if r["raw_split"] == s) for s in C.SPLITS},
            "families": len({r["family"] for r in recs}),
            "exact_duplicate_groups": dup["exact_groups"],
            "near_duplicate_pairs": dup["near_pairs"],
            "merge_groups": len(groups),
        },
        "protocols": {},
    }
    audit["protocols"]["official"] = materialize("official", official, manifest, args.force)
    audit["protocols"]["families"] = materialize("families", clean, manifest, args.force)
    C.write_csv(C.PROCESSED / "manifest.csv", manifest)
    C.write_json(C.PROCESSED / "split_audit.json", audit)
    print(C.read_text(C.PROCESSED / "split_audit.json"))
    print(f"清单 {len(manifest)} 行 → {C.PROCESSED / 'manifest.csv'}")


if __name__ == "__main__":
    main()
