"""Metal Arc Welding：按 run / cycle 两种划分口径的泄漏审计。"""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
CSV = ROOT / "data" / "raw" / "metal-arc-welding" / "processed_asimow_dataset.csv"
OUT = ROOT / "experiments" / "leakbench" / "results" / "maw"

VAL_IDS = [(3, 32), (3, 18), (1, 27), (3, 19), (3, 17), (2, 21), (1, 20), (1, 11)]
TEST_IDS = [(3, 3), (2, 10), (1, 24), (3, 24), (1, 32), (2, 1), (1, 10), (1, 16)]


def split_B_masks(y: np.ndarray, seed: int):
    """与 arcweld/src/baseline.py split_B 完全一致：按类别分层随机分周期 80/10/10。"""
    idx = np.where(y >= 0)[0]
    rng = np.random.default_rng(seed)
    tr, va, te = [], [], []
    for cls in (0, 1):
        c = idx[y[idx] == cls]
        c = rng.permutation(c)
        n = len(c)
        n_va, n_te = int(round(0.1 * n)), int(round(0.1 * n))
        te.extend(c[:n_te])
        va.extend(c[n_te:n_te + n_va])
        tr.extend(c[n_te + n_va:])
    masks = []
    for part in (tr, va, te):
        m = np.zeros(len(y), dtype=bool)
        m[part] = True
        masks.append(m)
    return tuple(masks)


def describe_split(mask, y, keys):
    runs = {tuple(int(v) for v in k) for k in keys[mask]}
    exps = sorted({int(e) for e, _ in runs})
    sub = y[mask]
    return {
        "cycles": int(mask.sum()),
        "labeled_cycles": int((sub >= 0).sum()),
        "runs": len(runs),
        "experiments": exps,
        "label_counts": {"bad_0": int((sub == 0).sum()), "good_1": int((sub == 1).sum()),
                         "unlabeled_-1": int((sub == -1).sum())},
    }


def leak(y, keys, eval_mask, ref_mask):
    ref_runs = {tuple(int(v) for v in k) for k in keys[ref_mask]}
    ev_runs = [tuple(int(v) for v in k) for k in keys[eval_mask]]
    hit_items = sum(1 for k in ev_runs if k in ref_runs)
    ev_run_set = set(ev_runs)
    return {
        "eval_items": int(len(ev_runs)),
        "items_in_ref_runs": int(hit_items),
        "item_leak_rate": round(hit_items / max(1, len(ev_runs)), 4),
        "eval_runs": len(ev_run_set),
        "runs_in_ref": len(ev_run_set & ref_runs),
        "run_leak_rate": round(len(ev_run_set & ref_runs) / max(1, len(ev_run_set)), 4),
    }


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(CSV, usecols=["experiment", "welding_run", "labels"],
                     dtype={"experiment": "int16", "welding_run": "int16", "labels": "int16"})
    y = df["labels"].to_numpy(dtype=np.int8)
    keys = df[["experiment", "welding_run"]].to_numpy(dtype=np.int16)
    n_rows = len(df)
    all_runs = {tuple(int(v) for v in k) for k in keys}
    n_lab = int((y >= 0).sum())

    # ---------- official run split ----------
    val_set, test_set = set(VAL_IDS), set(TEST_IDS)
    rk = [tuple(int(v) for v in k) for k in keys]
    val_m = np.array([k in val_set for k in rk])
    test_m = np.array([k in test_set for k in rk])
    lab_m = y >= 0
    train_m = lab_m & ~val_m & ~test_m
    val_m_lab = val_m & lab_m
    test_m_lab = test_m & lab_m

    official = {
        "protocol": "A_official_run_split",
        "reference": "train",
        "splits": {
            "train": describe_split(train_m, y, keys),
            "valid": describe_split(val_m_lab, y, keys),
            "test": describe_split(test_m_lab, y, keys),
        },
        "leak_to_train": {
            "valid": leak(y, keys, val_m_lab, train_m),
            "test": leak(y, keys, test_m_lab, train_m),
        },
    }
    # run-level overlap sets
    tr_runs = {rk[i] for i in np.flatnonzero(train_m)}
    va_runs = {rk[i] for i in np.flatnonzero(val_m_lab)}
    te_runs = {rk[i] for i in np.flatnonzero(test_m_lab)}
    official["run_overlap"] = {
        "train&valid": len(tr_runs & va_runs),
        "train&test": len(tr_runs & te_runs),
        "valid&test": len(va_runs & te_runs),
    }
    # experiment-level overlap (coarser than run)
    exp_by_split = {s: sorted({e for e, _ in r}) for s, r in
                    (("train", tr_runs), ("valid", va_runs), ("test", te_runs))}
    official["experiment_overlap"] = {
        "experiments_by_split": exp_by_split,
        "shared_across_splits": sorted(set.intersection(*[set(v) for v in exp_by_split.values()])),
    }

    # ---------- B: random cycle split ----------
    b_seeds = {}
    for seed in range(10):
        tr, va, te = split_B_masks(y, seed)
        b_seeds[str(seed)] = {
            "splits": {
                "train": describe_split(tr, y, keys),
                "valid": describe_split(va, y, keys),
                "test": describe_split(te, y, keys),
            },
            "leak_to_train": {
                "valid": leak(y, keys, va, tr),
                "test": leak(y, keys, te, tr),
            },
        }
    b0 = b_seeds["0"]
    tr0, va0, te0 = split_B_masks(y, 0)
    tr0_runs = {rk[i] for i in np.flatnonzero(tr0)}
    te0_runs = {rk[i] for i in np.flatnonzero(te0)}
    va0_runs = {rk[i] for i in np.flatnonzero(va0)}
    b0["run_overlap"] = {
        "train&valid": len(tr0_runs & va0_runs),
        "train&test": len(tr0_runs & te0_runs),
        "valid&test": len(va0_runs & te0_runs),
    }
    test_item_leaks = [b_seeds[str(s)]["leak_to_train"]["test"]["item_leak_rate"] for s in range(10)]
    test_run_leaks = [b_seeds[str(s)]["leak_to_train"]["test"]["run_leak_rate"] for s in range(10)]
    valid_item_leaks = [b_seeds[str(s)]["leak_to_train"]["valid"]["item_leak_rate"] for s in range(10)]
    b_summary = {
        "seeds": list(range(10)),
        "test_item_leak_rate_mean": round(float(np.mean(test_item_leaks)), 4),
        "test_item_leak_rate_range": [min(test_item_leaks), max(test_item_leaks)],
        "test_run_leak_rate_mean": round(float(np.mean(test_run_leaks)), 4),
        "test_run_leak_rate_range": [min(test_run_leaks), max(test_run_leaks)],
        "valid_item_leak_rate_mean": round(float(np.mean(valid_item_leaks)), 4),
    }

    out = {
        "dataset": "metal-arc-welding",
        "meta": {
            "title": "Metal Arc Welding (processed_asimow_dataset.csv)",
            "source": "data/raw/metal-arc-welding/processed_asimow_dataset.csv",
            "license": "CC-BY-4.0 (Zenodo 10017718)",
            "official_splits": "run-level: 52 train / 8 valid / 8 test runs (from README)",
        },
        "n_cycles": n_rows,
        "n_labeled_cycles": n_lab,
        "n_runs": len(all_runs),
        "n_experiments": len({e for e, _ in all_runs}),
        "label_counts": {"bad_0": int((y == 0).sum()), "good_1": int((y == 1).sum()),
                         "unlabeled_-1": int((y == -1).sum())},
        "protocols": {
            "A_official_run_split": official,
            "B_random_cycle_split_seed0": b0,
            "B_random_cycle_split_10seeds": b_summary,
        },
    }
    (OUT / "audit.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({
        "n_cycles": n_rows, "n_runs": len(all_runs),
        "official_test_leak": official["leak_to_train"]["test"],
        "B0_test_leak": b0["leak_to_train"]["test"],
        "B0_run_overlap": b0["run_overlap"],
        "B_10seed_test_item_leak_mean": b_summary["test_item_leak_rate_mean"],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()