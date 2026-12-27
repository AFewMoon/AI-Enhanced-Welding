"""Shared loader for the Metal Arc Welding processed dataset.

CSV layout (403 columns): `experiment, welding_run, labels, V_0..V_199, I_0..I_199`.
Labels: 0 = bad weld quality, 1 = good weld quality, -1 = unlabeled cycle.
Note: the Zenodo README names the column `label`, but the CSV ships `labels`.
"""

import os

import numpy as np
import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
CSV = os.path.join(ROOT, "data", "raw", "metal-arc-welding",
                   "processed_asimow_dataset.csv")
V_COLS = [f"V_{i}" for i in range(200)]
I_COLS = [f"I_{i}" for i in range(200)]
FEATURES = V_COLS + I_COLS
KEY_COLS = ["experiment", "welding_run", "labels"]

# Official IDs, transcribed from the dataset README (lines 17-18).
VAL_IDS = [(3, 32), (3, 18), (1, 27), (3, 19), (3, 17), (2, 21), (1, 20), (1, 11)]
TEST_IDS = [(3, 3), (2, 10), (1, 24), (3, 24), (1, 32), (2, 1), (1, 10), (1, 16)]


def load_frame():
    dtype = {"experiment": "int16", "welding_run": "int16", "labels": "int16"}
    cols = list(dtype) + FEATURES
    return pd.read_csv(CSV, dtype=dtype, usecols=cols)


def load_arrays():
    """Return (X float32 [N,400], y int8, run_keys int16 [N,2])."""
    df = load_frame()
    x = df[FEATURES].to_numpy(dtype=np.float32)
    y = df["labels"].to_numpy(dtype=np.int8)
    keys = df[["experiment", "welding_run"]].to_numpy(dtype=np.int16)
    return x, y, keys


def hash_file(path, chunk=1 << 20):
    import hashlib
    md5, sha = hashlib.md5(), hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            buf = fh.read(chunk)
            if not buf:
                break
            md5.update(buf)
            sha.update(buf)
    return md5.hexdigest(), sha.hexdigest()
