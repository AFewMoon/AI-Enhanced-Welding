"""Quality-classification baselines for the Metal Arc Welding dataset.

Two evaluation protocols, identical models and metrics, so the gap between
them isolates the run-level leakage of a naive random cycle-level split:

  A  official run-level split (8 validation + 8 test welding runs, train = rest)
  B  random cycle-level 80/10/10 split (seed 0), the common but leaky setup

Models: majority class, logistic regression, histogram gradient boosting,
1-D CNN (PyTorch, 5 seeds averaged; 1 seed if no CUDA).
"""

import json
import os
import sys
import time

# The DSH Windows sandbox denies named-pipe creation, which breaks joblib's
# threading backend.  Forcing a single OpenMP thread makes sklearn fall back to
# the sequential backend inside HistGradientBoosting without changing results.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import loader  # noqa: E402

from sklearn.ensemble import HistGradientBoostingClassifier  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import (accuracy_score, average_precision_score,  # noqa: E402
                             balanced_accuracy_score, confusion_matrix, f1_score)
from sklearn.preprocessing import StandardScaler  # noqa: E402

OUT_DIR = os.path.join(loader.ROOT, "experiments", "arcweld", "results")


# ---------------------------------------------------------------- metrics ----
def evaluate(y, pred, prob=None):
    cm = confusion_matrix(y, pred, labels=[0, 1])
    out = {
        "n": int(len(y)),
        "accuracy": round(float(accuracy_score(y, pred)), 5),
        "balanced_accuracy": round(float(balanced_accuracy_score(y, pred)), 5),
        "macro_f1": round(float(f1_score(y, pred, average="macro")), 5),
        "support": {"bad": int((y == 0).sum()), "good": int((y == 1).sum())},
        "confusion_matrix": {"tn": int(cm[0, 0]), "fp": int(cm[0, 1]),
                             "fn": int(cm[1, 0]), "tp": int(cm[1, 1])},
    }
    if prob is not None:
        out["pr_auc"] = round(float(average_precision_score(y, prob)), 5)
    return out


def pick_threshold(y, prob):
    """Threshold on the positive class that maximises balanced accuracy."""
    best_t, best = 0.5, -1.0
    for t in np.arange(0.10, 0.91, 0.01):
        pred = (prob >= t).astype(np.int8)
        ba = balanced_accuracy_score(y, pred)
        if ba > best:
            best, best_t = ba, float(t)
    return best_t


# --------------------------------------------------------------- models -----
def run_majority(ytr, Xva, yva, Xte, yte):
    cls = int(np.bincount(ytr).argmax())
    p_va = np.full(len(yva), cls, dtype=np.int8)
    p_te = np.full(len(yte), cls, dtype=np.int8)
    prior = float(np.mean(ytr == 1))
    return {"val": evaluate(yva, p_va, np.full(len(yva), prior)),
            "test": evaluate(yte, p_te, np.full(len(yte), prior))}


def run_logreg(Xtr, ytr, Xva, yva, Xte, yte, seed=0):
    sc = StandardScaler()
    Xtr_s = sc.fit_transform(Xtr)
    Xva_s = sc.transform(Xva)
    Xte_s = sc.transform(Xte)
    clf = LogisticRegression(max_iter=1000, class_weight="balanced",
                             random_state=seed)
    t0 = time.time()
    clf.fit(Xtr_s, ytr)
    fit_s = time.time() - t0
    p_va = clf.predict_proba(Xva_s)[:, 1]
    p_te = clf.predict_proba(Xte_s)[:, 1]
    t_star = pick_threshold(yva, p_va)
    return {
        "val": evaluate(yva, (p_va >= 0.5).astype(np.int8), p_va),
        "test": evaluate(yte, (p_te >= 0.5).astype(np.int8), p_te),
        "test_at_val_threshold": {
            "threshold": round(t_star, 3),
            "metrics": evaluate(yte, (p_te >= t_star).astype(np.int8), p_te),
        },
        "fit_seconds": round(fit_s, 1),
    }


def run_hgb(Xtr, ytr, Xva, yva, Xte, yte, seed=0):
    clf = HistGradientBoostingClassifier(
        max_iter=200, learning_rate=0.08, max_leaf_nodes=31,
        early_stopping=True, validation_fraction=0.1, n_iter_no_change=20,
        random_state=seed, class_weight="balanced")
    t0 = time.time()
    clf.fit(Xtr, ytr)
    fit_s = time.time() - t0
    p_va = clf.predict_proba(Xva)[:, 1]
    p_te = clf.predict_proba(Xte)[:, 1]
    t_star = pick_threshold(yva, p_va)
    return {
        "val": evaluate(yva, (p_va >= 0.5).astype(np.int8), p_va),
        "test": evaluate(yte, (p_te >= 0.5).astype(np.int8), p_te),
        "test_at_val_threshold": {
            "threshold": round(t_star, 3),
            "metrics": evaluate(yte, (p_te >= t_star).astype(np.int8), p_te),
        },
        "fit_seconds": round(fit_s, 1),
    }


def run_cnn(Xtr, ytr, Xva, yva, Xte, yte, seeds):
    import torch
    import torch.nn as nn

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        # cuDNN autotuning made repeated runs differ by ~0.015 macro-F1.
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.use_deterministic_algorithms(True)
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    mu = Xtr.mean(axis=0, keepdims=True)
    sd = Xtr.std(axis=0, keepdims=True) + 1e-6

    def prep(x):
        z = ((x - mu) / sd).astype(np.float32).reshape(-1, 2, 200)
        return torch.from_numpy(z)

    Xtr_t, Xva_t, Xte_t = prep(Xtr), prep(Xva), prep(Xte)
    ytr_t = torch.from_numpy(ytr.astype(np.int64))
    counts = np.bincount(ytr, minlength=2).astype(np.float64)
    weights = torch.tensor((counts.sum() / (2 * counts)), dtype=torch.float32,
                           device=device)

    per_seed = []
    for seed in seeds:
        torch.manual_seed(seed)
        model = nn.Sequential(
            nn.Conv1d(2, 32, 7, padding=3), nn.BatchNorm1d(32), nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(32, 64, 5, padding=2), nn.BatchNorm1d(64), nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(64, 128, 5, padding=2), nn.BatchNorm1d(128), nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(128, 128, 3, padding=1), nn.BatchNorm1d(128), nn.ReLU(),
            nn.AdaptiveAvgPool1d(1), nn.Flatten(), nn.Dropout(0.2),
            nn.Linear(128, 2),
        ).to(device)
        opt = torch.optim.Adam(model.parameters(), lr=1e-3)
        lossf = nn.CrossEntropyLoss(weight=weights)
        n = len(Xtr_t)
        bs = 256
        for _epoch in range(12):
            order = rng.permutation(n)
            model.train()
            for i in range(0, n, bs):
                idx = torch.from_numpy(order[i:i + bs])
                xb, yb = Xtr_t[idx].to(device), ytr_t[idx].to(device)
                opt.zero_grad()
                loss = lossf(model(xb), yb)
                loss.backward()
                opt.step()
        model.eval()
        probs = []
        with torch.no_grad():
            for xb in (Xva_t, Xte_t):
                logits = model(xb.to(device))
                probs.append(torch.softmax(logits, dim=1)[:, 1].cpu().numpy())
        per_seed.append(probs)

    def agg(split_idx):
        accs, bas, f1s, aps = [], [], [], []
        cm = np.zeros((2, 2), dtype=np.int64)
        y = yva if split_idx == 0 else yte
        for ps in per_seed:
            p = ps[split_idx]
            pred = (p >= 0.5).astype(np.int8)
            accs.append(accuracy_score(y, pred))
            bas.append(balanced_accuracy_score(y, pred))
            f1s.append(f1_score(y, pred, average="macro"))
            aps.append(average_precision_score(y, p))
            cm += confusion_matrix(y, pred, labels=[0, 1])
        return {"accuracy": round(float(np.mean(accs)), 5),
                "balanced_accuracy": round(float(np.mean(bas)), 5),
                "macro_f1": round(float(np.mean(f1s)), 5),
                "pr_auc": round(float(np.mean(aps)), 5),
                "accuracy_std": round(float(np.std(accs, ddof=1)), 5),
                "balanced_accuracy_std": round(float(np.std(bas, ddof=1)), 5),
                "macro_f1_std": round(float(np.std(f1s, ddof=1)), 5),
                "support": {"bad": int((y == 0).sum()),
                            "good": int((y == 1).sum())},
                "confusion_matrix": {"tn": int(cm[0, 0]), "fp": int(cm[0, 1]),
                                     "fn": int(cm[1, 0]), "tp": int(cm[1, 1])},
                "confusion_matrix_note": "summed over seeds"}

    return {"seeds": [int(s) for s in seeds], "device": str(device),
            "val": agg(0), "test": agg(1)}


# ---------------------------------------------------------------- splits ----
def split_A(y, keys):
    val_set = {tuple(t) for t in loader.VAL_IDS}
    test_set = {tuple(t) for t in loader.TEST_IDS}
    rk = [tuple(int(v) for v in k) for k in keys]
    val_m = np.array([k in val_set for k in rk])
    test_m = np.array([k in test_set for k in rk])
    train_m = (y >= 0) & ~val_m & ~test_m
    return (train_m, val_m & (y >= 0), test_m & (y >= 0))


def split_B(y, seed=0):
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
    sub = y[mask]
    return {"cycles": int(mask.sum()),
            "label_counts": {"bad": int((sub == 0).sum()),
                             "good": int((sub == 1).sum())},
            "runs": len({tuple(int(v) for v in k) for k in keys[mask]})}


def leak_rate(y, keys, eval_mask, train_mask):
    train_runs = {tuple(int(v) for v in k) for k in keys[train_mask]}
    ev = keys[eval_mask]
    hits = sum(1 for k in ev if tuple(int(v) for v in k) in train_runs)
    return round(hits / max(1, len(ev)), 4)


def main():
    t_all = time.time()
    X, y, keys = loader.load_arrays()
    print(f"loaded X{X.shape} label counts={np.bincount(y + 1, minlength=3)}")

    seeds = [0, 1, 2, 3, 4] if _cuda_available() else [0]
    results = {
        "dataset": "metal-arc-welding",
        "generated_by": "experiments/arcweld/src/baseline.py",
        "label_semantics": {"0": "bad weld quality", "1": "good weld quality",
                            "-1": "unlabeled (excluded from training/eval)"},
        "protocols": {},
        "env": _env(),
    }

    for name in ("A_official_run_split", "B_random_cycle_split"):
        if name.startswith("A"):
            tr_m, va_m, te_m = split_A(y, keys)
        else:
            tr_m, va_m, te_m = split_B(y)
        Xtr, ytr = X[tr_m], y[tr_m]
        Xva, yva = X[va_m], y[va_m]
        Xte, yte = X[te_m], y[te_m]
        entry = {
            "train": describe_split(tr_m, y, keys),
            "val": describe_split(va_m, y, keys),
            "test": describe_split(te_m, y, keys),
            "leakage": {
                "val_run_in_train_rate": leak_rate(y, keys, va_m, tr_m),
                "test_run_in_train_rate": leak_rate(y, keys, te_m, tr_m),
            },
            "models": {},
        }
        print(f"[{name}] train={len(ytr)} val={len(yva)} test={len(yte)} "
              f"leak(test)={entry['leakage']['test_run_in_train_rate']}")

        t0 = time.time()
        entry["models"]["majority"] = run_majority(ytr, Xva, yva, Xte, yte)
        print(f"  majority done {time.time() - t0:.0f}s")

        t0 = time.time()
        entry["models"]["logreg"] = run_logreg(Xtr, ytr, Xva, yva, Xte, yte)
        print(f"  logreg done {time.time() - t0:.0f}s")

        t0 = time.time()
        entry["models"]["hist_gbdt"] = run_hgb(Xtr, ytr, Xva, yva, Xte, yte)
        print(f"  hist_gbdt done {time.time() - t0:.0f}s")

        t0 = time.time()
        entry["models"]["cnn_1d"] = run_cnn(Xtr, ytr, Xva, yva, Xte, yte, seeds)
        print(f"  cnn_1d done {time.time() - t0:.0f}s")

        results["protocols"][name] = entry

    a = results["protocols"]["A_official_run_split"]["models"]
    b = results["protocols"]["B_random_cycle_split"]["models"]
    results["leakage_delta"] = {}
    for m in ("logreg", "hist_gbdt", "cnn_1d"):
        if m in a and m in b:
            results["leakage_delta"][m] = {
                "test_macro_f1_A": a[m]["test"]["macro_f1"],
                "test_macro_f1_B": b[m]["test"]["macro_f1"],
                "delta_f1_B_minus_A": round(
                    b[m]["test"]["macro_f1"] - a[m]["test"]["macro_f1"], 5),
                "test_balanced_acc_A": a[m]["test"]["balanced_accuracy"],
                "test_balanced_acc_B": b[m]["test"]["balanced_accuracy"],
            }
    results["elapsed_seconds"] = round(time.time() - t_all, 1)

    os.makedirs(OUT_DIR, exist_ok=True)
    with open(os.path.join(OUT_DIR, "baseline.json"), "w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=2, ensure_ascii=False)
    print(json.dumps(results["leakage_delta"], indent=2))
    return 0


def _cuda_available():
    try:
        import torch
        return torch.cuda.is_available()
    except Exception:  # noqa: BLE001
        return False


def _env():
    import platform
    env = {"python": platform.python_version(), "numpy": np.__version__}
    for mod, key in (("pandas", "pandas"), ("sklearn", "scikit_learn"),
                     ("torch", "torch")):
        try:
            m = __import__(mod)
            env[key] = m.__version__
        except Exception:  # noqa: BLE001
            env[key] = None
    try:
        import torch
        env["torch_cuda"] = torch.cuda.is_available()
        if torch.cuda.is_available():
            env["gpu"] = torch.cuda.get_device_name(0)
    except Exception:  # noqa: BLE001
        env["torch_cuda"] = None
    return env


if __name__ == "__main__":
    sys.exit(main())
