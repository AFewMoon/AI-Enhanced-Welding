"""生成 random_item 协议（保留官方样本数的样本级随机划分；1,619 / 283 / 126，即 79.8% / 14.0% / 6.2%）。

数量与 official 完全一致（1619 / 283 / 126），不看家族、不看重复，只随机打乱。
用途：E3 对照——如果默认随机划分同样泄漏，分数应与 official 一样虚高。
"""
from __future__ import annotations

import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import common as C
import prepare_data as P

SEED_RANDOM_ITEM = 20261226
PROTOCOL = "random_item"


def main() -> None:
    C.ensure_dirs()
    recs = P.scan_raw()
    print(f"扫描 {len(recs)} 图", flush=True)
    P.annotate(recs)
    idx = list(range(len(recs)))
    random.Random(SEED_RANDOM_ITEM).shuffle(idx)
    n_train, n_valid = 1619, 283
    assign = {
        "train": [recs[i] for i in idx[:n_train]],
        "valid": [recs[i] for i in idx[n_train:n_train + n_valid]],
        "test": [recs[i] for i in idx[n_train + n_valid:]],
    }
    manifest: list[dict] = []
    audit = P.materialize(PROTOCOL, assign, manifest, force=True)
    # 追加到总 manifest / split_audit.json（保留 official、families 行）
    manifest_p = C.PROCESSED / "manifest.csv"
    old_rows = C.read_csv(manifest_p) if manifest_p.exists() else []
    keep = [r for r in old_rows if r.get("protocol") != PROTOCOL]
    fields: list[str] = []
    for r in keep + manifest:
        for k in r:
            if k not in fields:
                fields.append(k)
    C.write_csv(manifest_p, keep + manifest, fields)
    audit_p = C.PROCESSED / "split_audit.json"
    full_audit = C.read_json(audit_p) if audit_p.exists() else {"raw": {}, "protocols": {}}
    full_audit.setdefault("protocols", {})[PROTOCOL] = audit
    C.write_json(audit_p, full_audit)

    # 泄漏摘要：随机划分下 test 中同族/同 dHash 的图像比例
    train_fams = {r["family"] for r in assign["train"]}
    train_sha = {r["sha"] for r in assign["train"]}
    leak = {}
    for s in ("valid", "test"):
        rows = assign[s]
        fam_hit = sum(1 for r in rows if r["family"] in train_fams)
        sha_hit = sum(1 for r in rows if r["sha"] in train_sha)
        leak[s] = {"items": len(rows),
                   "family_leak_rate": round(fam_hit / len(rows), 4),
                   "exact_dup_rate": round(sha_hit / len(rows), 4)}
    print(f"{PROTOCOL}: sizes=" + str({s: len(v) for s, v in assign.items()}))
    print("leak:", leak)
    print("audit:", audit)


if __name__ == "__main__":
    main()