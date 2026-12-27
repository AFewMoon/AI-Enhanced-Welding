"""leakbench 核心：哈希、并查集、通用泄漏审计。

只依赖 numpy + Pillow。图像适配器把数据集整理成 records：
    {"id": str, "split": str, "sha": str|None, "dhash": int|None,
     "groups": {variant_name: group_id}, "label": str|None}
然后交给 audit_records() 统一计算。
"""
from __future__ import annotations

import hashlib
import os
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

THRESHOLDS = (4, 6, 8, 10, 12)
MAIN_THRESHOLD = 8


def lp(path: str | os.PathLike) -> str:
    """Windows 超长路径前缀。"""
    p = os.path.abspath(os.fspath(path))
    if os.name == "nt" and not p.startswith("\\\\?\\"):
        return "\\\\?\\" + p
    return p


def sha256_file(path: str | os.PathLike, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(lp(path), "rb") as fh:
        for buf in iter(lambda: fh.read(chunk), b""):
            h.update(buf)
    return h.hexdigest()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def dhash_pil(im: Image.Image, size: int = 8) -> int:
    gray = im.convert("L").resize((size + 1, size), Image.BILINEAR)
    px = np.asarray(gray, dtype=np.int16)
    bits = (px[:, 1:] > px[:, :-1]).ravel()
    value = 0
    for bit in bits:
        value = (value << 1) | int(bit)
    return value


def dhash_file(path: str | os.PathLike, size: int = 8) -> int:
    with Image.open(lp(path)) as im:
        return dhash_pil(im, size)


class UF:
    def __init__(self, n: int):
        self.p = list(range(n))
        self.sz = [1] * n

    def find(self, a: int) -> int:
        p = self.p
        while p[a] != a:
            p[a] = p[p[a]]
            a = p[a]
        return a

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return
        if self.sz[ra] < self.sz[rb]:
            ra, rb = rb, ra
        self.p[rb] = ra
        self.sz[ra] += self.sz[rb]


def components(uf: UF) -> dict[int, list[int]]:
    out: dict[int, list[int]] = defaultdict(list)
    for i in range(len(uf.p)):
        out[uf.find(i)].append(i)
    return out


def nearest_reference_shares(hashes: np.ndarray, splits: np.ndarray, ref: str,
                             thresholds=THRESHOLDS, chunk: int = 256) -> dict:
    """每个非 ref 划分里，最近邻（到 ref）汉明距离 <= T 的样本占比。"""
    ref_idx = np.flatnonzero(splits == ref)
    if len(ref_idx) == 0:
        return {}
    ref_h = hashes[ref_idx]
    out = {}
    for split in sorted(set(splits) - {ref}):
        idx = np.flatnonzero(splits == split)
        mins = np.empty(len(idx), dtype=np.int16)
        for a in range(0, len(idx), chunk):
            rows = idx[a:a + chunk]
            d = np.bitwise_count(hashes[rows, None] ^ ref_h[None, :])
            mins[a:a + chunk] = d.min(axis=1)
        out[split] = {
            "images": int(len(idx)),
            "shares": {str(t): round(float((mins <= t).mean()), 4) for t in thresholds},
            "median_nearest": int(np.median(mins)),
        }
    return out


def audit_records(records: list[dict], name: str, main_family: str,
                  thresholds=THRESHOLDS, main_threshold: int = MAIN_THRESHOLD,
                  ref: str = "train", meta: dict | None = None) -> dict:
    """统一审计：分组泄漏、精确重复、近重复（多阈值）、推荐分组。"""
    n = len(records)
    splits = np.array([r["split"] for r in records], dtype=object)
    split_names = list(dict.fromkeys(str(s) for s in splits))
    if ref not in split_names:
        ref = None
    counts = {s: int((splits == s).sum()) for s in split_names}

    # ---------- 分组泄漏（各 family 口径） ----------
    variants = list(records[0]["groups"].keys()) if records else []
    group_leak = {}
    for v in variants:
        g = np.array([str(r["groups"].get(v, "")) for r in records], dtype=object)
        g_by_split = {s: set(g[splits == s]) for s in split_names}
        per_split = {}
        for s in split_names:
            if ref is None or s == ref:
                continue
            inter = g_by_split[s] & g_by_split[ref]
            items_hit = int(np.isin(g[splits == s], list(inter)).sum()) if inter else 0
            per_split[s] = {
                "groups": len(g_by_split[s]),
                "groups_in_ref": len(inter),
                "group_leak_rate": round(len(inter) / max(1, len(g_by_split[s])), 4),
                "items": counts[s],
                "items_leaked": items_hit,
                "item_leak_rate": round(items_hit / max(1, counts[s]), 4),
            }
        pair_overlap = {}
        for i, a in enumerate(split_names):
            for b in split_names[i + 1:]:
                pair_overlap[f"{a}&{b}"] = len(g_by_split[a] & g_by_split[b])
        group_leak[v] = {
            "n_groups_total": len(set(g)),
            "splits": per_split,
            "pair_overlap": pair_overlap,
        }

    # ---------- 精确重复（sha256） ----------
    sha_to_idx = defaultdict(list)
    for i, r in enumerate(records):
        if r.get("sha"):
            sha_to_idx[r["sha"]].append(i)
    exact_groups = [v for v in sha_to_idx.values() if len(v) > 1]
    cross_exact = []
    for idxs in exact_groups:
        sp = {splits[i] for i in idxs}
        if len(sp) > 1:
            cross_exact.append(idxs)
    exact_hit_items = {s: set() for s in split_names}
    for idxs in cross_exact:
        for i in idxs:
            exact_hit_items[splits[i]].add(i)
    exact = {
        "n_exact_dup_groups": len(exact_groups),
        "n_exact_dup_items": int(sum(len(v) for v in exact_groups)),
        "n_cross_split_groups": len(cross_exact),
        "per_split": {
            s: {"items": counts[s], "items_with_cross_split_dup": len(exact_hit_items[s]),
                "share": round(len(exact_hit_items[s]) / max(1, counts[s]), 4)}
            for s in split_names
        },
    }
    if ref is not None:
        ref_sha = {records[i]["sha"] for i in np.flatnonzero(splits == ref) if records[i].get("sha")}
        for s in split_names:
            if s == ref:
                continue
            hit = sum(1 for i in np.flatnonzero(splits == s) if records[i].get("sha") in ref_sha)
            exact["per_split"][s]["share_matching_ref"] = round(hit / max(1, counts[s]), 4)

    # ---------- 近重复（dHash，多种阈值） ----------
    hashes_present = all(r.get("dhash") is not None for r in records)
    near = None
    if hashes_present:
        hashes = np.array([int(r["dhash"]) for r in records], dtype=np.uint64)
        split_id = {s: i for i, s in enumerate(split_names)}
        s_codes = np.array([split_id[s] for s in splits], dtype=np.int8)
        ufs = {t: UF(n) for t in thresholds}
        pair_counts = {t: Counter() for t in thresholds}
        chunk = 256
        for a in range(0, n, chunk):
            b = min(n, a + chunk)
            d = np.bitwise_count(hashes[a:b, None] ^ hashes[None, :])  # (cb, n) uint8
            for t in thresholds:
                ii, jj = np.nonzero(d <= t)
                gi = ii + a
                keep = jj > gi
                if not keep.any():
                    continue
                gi, jj = gi[keep], jj[keep]
                for x, y in zip(gi.tolist(), jj.tolist()):
                    ufs[t].union(x, y)
                # pair split counts
                ca, cb = s_codes[gi], s_codes[jj]
                for si in range(len(split_names)):
                    for sj in range(si + 1, len(split_names)):
                        cnt = int(((ca == si) & (cb == sj)).sum() + ((ca == sj) & (cb == si)).sum())
                        if cnt:
                            pair_counts[t][f"{split_names[si]}&{split_names[sj]}"] += cnt
        near = {"thresholds": {}, "reference_nearest": None}
        for t in thresholds:
            comps = components(ufs[t])
            cross_comps = [c for c in comps.values() if len({splits[i] for i in c}) > 1]
            hit_items = {s: set() for s in split_names}
            for c in cross_comps:
                for i in c:
                    hit_items[splits[i]].add(i)
            per_split = {}
            for s in split_names:
                d_s = {"items": counts[s], "items_in_cross_split_near_dup": len(hit_items[s]),
                       "share": round(len(hit_items[s]) / max(1, counts[s]), 4)}
                if ref is not None and s != ref:
                    # 与参考划分（train）连通（含单跳/链式）的样本
                    ref_comp_ids = {ufs[t].find(i) for i in np.flatnonzero(splits == ref)}
                    in_ref = sum(1 for i in np.flatnonzero(splits == s) if ufs[t].find(i) in ref_comp_ids)
                    d_s["items_linked_to_ref"] = in_ref
                    d_s["share_linked_to_ref"] = round(in_ref / max(1, counts[s]), 4)
                per_split[s] = d_s
            near["thresholds"][str(t)] = {
                "n_components": len(comps),
                "n_cross_split_components": len(cross_comps),
                "n_cross_split_items": int(sum(len(x) for x in hit_items.values())),
                "pair_counts": dict(pair_counts[t]),
                "per_split": per_split,
                "largest_component": int(max((len(c) for c in comps.values()), default=0)),
            }
        near["reference_nearest"] = (
            nearest_reference_shares(hashes, splits, ref, thresholds=thresholds)
            if ref is not None else None
        )
        # 推荐分组 = 主 family 并近重复（主阈值）连通
        g_main = np.array([str(r["groups"].get(main_family, "")) for r in records], dtype=object)
        uf_rec = UF(n)
        first: dict[tuple, int] = {}
        for i, gv in enumerate(g_main):
            key = ("g", gv)
            if key in first:
                uf_rec.union(first[key], i)
            else:
                first[key] = i
        for i, r in enumerate(records):
            if r.get("sha"):
                key = ("s", r["sha"])
                if key in first:
                    uf_rec.union(first[key], i)
                else:
                    first[key] = i
        for comp in components(ufs[main_threshold]).values():
            for i in comp[1:]:
                uf_rec.union(comp[0], i)
        rec_comps = components(uf_rec)
        sizes = np.array([len(c) for c in rec_comps.values()])
        near["recommended_groups"] = {
            "rule": f"union({main_family}, sha256, dhash<={main_threshold})",
            "n_groups": len(rec_comps),
            "largest_group": int(sizes.max()) if len(sizes) else 0,
            "n_singleton_groups": int((sizes == 1).sum()),
            "n_groups_spanning_official_splits": int(
                sum(1 for c in rec_comps.values() if len({splits[i] for i in c}) > 1)),
        }

    out = {
        "dataset": name,
        "meta": meta or {},
        "n_items": n,
        "splits": split_names,
        "counts": counts,
        "groups": group_leak,
        "exact_duplicates": exact,
        "near_duplicates": near,
    }
    return out