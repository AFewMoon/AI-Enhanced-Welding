"""Structural + label + official-split audit of the Metal Arc Welding dataset.

Writes experiments/arcweld/results/audit.json and two figures.
"""

import json
import os
import sys
from collections import Counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import loader  # noqa: E402

OUT_DIR = os.path.join(loader.ROOT, "experiments", "arcweld", "results")
FIG_DIR = os.path.join(loader.ROOT, "experiments", "arcweld", "figures")

EXPECTED_COLS = loader.KEY_COLS + loader.FEATURES


def run_key_set(keys):
    return {tuple(int(v) for v in k) for k in keys}


def main():
    assert os.path.exists(loader.CSV), f"missing {loader.CSV}"
    df = loader.load_frame()
    n_rows = len(df)
    md5, sha = loader.hash_file(loader.CSV)

    labels = df["labels"].to_numpy(dtype=np.int16)
    label_counts = {str(k): int(v) for k, v in sorted(Counter(labels).items())}
    labeled = int(np.sum(labels >= 0))
    bad = int(np.sum(labels == 0))
    good = int(np.sum(labels == 1))

    feat = df[loader.FEATURES]
    nan_rows = int(feat.isna().any(axis=1).sum())
    inf_mask = np.isinf(feat.to_numpy(dtype=np.float32)).any(axis=1)
    inf_rows = int(inf_mask.sum())
    dup_rows = int(df.duplicated().sum())

    keys = df[["experiment", "welding_run"]].to_numpy(dtype=np.int16)
    run_list = [tuple(int(v) for v in k) for k in keys]
    run_names = sorted(set(run_list))
    per_run = Counter(run_list)
    vals = np.array(sorted(per_run.values()))

    val_ids = set(loader.VAL_IDS)
    test_ids = set(loader.TEST_IDS)
    train_runs = set(run_names) - val_ids - test_ids
    missing_val = sorted(val_ids - set(run_names))
    missing_test = sorted(test_ids - set(run_names))
    overlap = sorted(val_ids & test_ids)
    leaked_train_val = sorted(train_runs & val_ids)
    leaked_train_test = sorted(train_runs & test_ids)

    def split_rows(id_set):
        mask = np.array([k in id_set for k in run_list])
        lab = labels[mask]
        cnt = Counter(int(v) for v in lab)
        return {"runs": len(id_set & set(run_names)),
                "cycles": int(mask.sum()),
                "labeled_cycles": int((lab >= 0).sum()),
                "label_counts": {str(k): int(v) for k, v in sorted(cnt.items())}}

    schema = list(df.columns)
    schema_ok = schema == EXPECTED_COLS
    extra = [c for c in schema if c not in EXPECTED_COLS]
    absent = [c for c in EXPECTED_COLS if c not in schema]

    run_label_counts = {}
    for k, v in zip(run_list, labels):
        run_label_counts.setdefault(k, Counter())[int(v)] += 1
    all_unlabeled_runs = sorted(k for k, c in run_label_counts.items()
                                if set(c) == {-1})

    audit = {
        "dataset": "metal-arc-welding",
        "zenodo_record": "10017718",
        "generated_by": "experiments/arcweld/src/audit.py",
        "file": {"path": os.path.relpath(loader.CSV, loader.ROOT),
                 "bytes": os.path.getsize(loader.CSV), "md5": md5, "sha256": sha},
        "table": {"rows": n_rows, "columns": len(schema)},
        "schema": {"expected_columns": len(EXPECTED_COLS), "ok": schema_ok,
                   "extra_columns": extra, "missing_columns": absent,
                   "first_three": schema[:3],
                   "readme_column_name": "label",
                   "actual_column_name": "labels",
                   "readme_matches_csv": False,
                   "readme_file_name": "preprocessed_data.csv",
                   "actual_file_name": os.path.basename(loader.CSV)},
        "missingness": {"nan_rows": nan_rows, "inf_rows": inf_rows},
        "duplicates": {"exact_duplicate_rows": dup_rows},
        "labels": {"counts": label_counts, "labeled_cycles": labeled,
                   "unlabeled_cycles": n_rows - labeled,
                   "bad_0": bad, "good_1": good,
                   "good_rate_of_labeled": round(good / labeled, 6) if labeled else None},
        "runs": {"n_runs": len(run_names), "n_experiments":
                 len({k[0] for k in run_names}),
                 "experiment_counts": {str(k): sum(1 for r in run_names if r[0] == k)
                                       for k in sorted({r[0] for r in run_names})},
                 "cycles_per_run": {"min": int(vals.min()), "max": int(vals.max()),
                                    "median": float(np.median(vals)),
                                    "mean": round(float(vals.mean()), 2),
                                    "total_cycles": int(vals.sum())},
                 "all_unlabeled_runs": all_unlabeled_runs},
        "official_split": {
            "validation_ids": [list(t) for t in loader.VAL_IDS],
            "test_ids": [list(t) for t in loader.TEST_IDS],
            "missing_in_data": {"validation": missing_val, "test": missing_test},
            "val_test_overlap": overlap,
            "train_runs": len(train_runs),
            "train_rows": split_rows(train_runs)["cycles"],
            "validation": split_rows(val_ids),
            "test": split_rows(test_ids),
            "leak_checks": {"train_val_run_overlap": leaked_train_val,
                            "train_test_run_overlap": leaked_train_test},
        },
    }

    os.makedirs(OUT_DIR, exist_ok=True)
    os.makedirs(FIG_DIR, exist_ok=True)
    with open(os.path.join(OUT_DIR, "audit.json"), "w", encoding="utf-8") as fh:
        json.dump(audit, fh, indent=2, ensure_ascii=False)

    # fig1: label distribution
    fig, ax = plt.subplots(figsize=(5, 3.2))
    ks = ["-1", "0", "1"]
    names = {"-1": "unlabeled (-1)", "0": "bad (0)", "1": "good (1)"}
    colors = {"-1": "#9e9e9e", "0": "#d84315", "1": "#2e7d32"}
    counts = [label_counts.get(k, 0) for k in ks]
    ax.bar([names[k] for k in ks], counts, color=[colors[k] for k in ks])
    for i, c in enumerate(counts):
        ax.text(i, c, f"{c}\n{100 * c / n_rows:.1f}%", ha="center", va="bottom",
                fontsize=8)
    ax.set_ylabel("cycles")
    ax.set_title(f"Label distribution (n={n_rows:,})")
    ax.margins(y=0.2)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "fig1_label_dist.png"), dpi=150)
    plt.close(fig)

    # fig2: cycles per run
    fig, ax = plt.subplots(figsize=(5, 3.2))
    ax.hist(vals, bins=40, color="#1565c0")
    ax.set_xlabel("cycles per welding run")
    ax.set_ylabel("number of runs")
    ax.set_title(f"Cycles per run (n_runs={len(run_names)})")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "fig2_run_cycles.png"), dpi=150)
    plt.close(fig)

    print(json.dumps({"rows": n_rows, "cols": len(schema), "schema_ok": schema_ok,
                      "labels": label_counts, "missing": {"val": missing_val,
                                                          "test": missing_test},
                      "overlap": overlap, "md5_ok": md5 ==
                      "8245bfaa33d432341a2a9e7d4b4082b5"}, indent=2))
    if not schema_ok or missing_val or missing_test or overlap:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
