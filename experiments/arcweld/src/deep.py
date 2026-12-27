"""Small-parameter deep models for the Metal Arc Welding quality task.

Three architectures (TCN / tiny Transformer / ResNet1D) plus the 1-D CNN
reference, all trained locally on the 2x200 current/voltage cycles:

  * protocol A  official run-level split, 5 seeds per model
  * run_cv      5-fold run-level cross validation over all 68 welding runs

Everything reuses ``baseline.py``'s split/metric helpers and the same
training recipe as the CNN baseline (train-only standardisation, class
weights, Adam 1e-3, batch 256, fixed 12 epochs, threshold 0.5).  Deliberately
no validation-based early stopping or threshold tuning: with only 8 validation
runs that was shown to be unreliable (docs/research/03-arc-welding-check.md).

Usage (from experiments/arcweld):

    ../../.venv/Scripts/python.exe src/deep.py --quick   # smoke test
    ../../.venv/Scripts/python.exe src/deep.py           # full run
"""

import argparse
import json
import os
import sys
import time

# The DSH Windows sandbox denies named-pipe creation; keep sklearn (imported
# through baseline) on the sequential backend, as in baseline.py.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import baseline  # noqa: E402
import loader  # noqa: E402

import torch  # noqa: E402
import torch.nn as nn  # noqa: E402

RESULTS_DIR = os.path.join(loader.ROOT, "experiments", "arcweld", "results")
DEFAULT_OUT = os.path.join(RESULTS_DIR, "deep.json")

NEW_MODELS = ("tcn", "transformer", "resnet1d")
ALL_MODELS = ("cnn_1d",) + NEW_MODELS
METRICS = ("accuracy", "balanced_accuracy", "macro_f1", "pr_auc")


# ---------------------------------------------------------------- models -----
class ResidualBlock1d(nn.Module):
    """Two 3x3 convs + skip; stride 2 halves the length."""

    def __init__(self, cin, cout, stride=1):
        super().__init__()
        self.conv1 = nn.Conv1d(cin, cout, 3, stride=stride, padding=1,
                               bias=False)
        self.bn1 = nn.BatchNorm1d(cout)
        self.conv2 = nn.Conv1d(cout, cout, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm1d(cout)
        self.short = None
        if stride != 1 or cin != cout:
            self.short = nn.Sequential(
                nn.Conv1d(cin, cout, 1, stride=stride, bias=False),
                nn.BatchNorm1d(cout),
            )

    def forward(self, x):
        h = torch.relu(self.bn1(self.conv1(x)))
        h = self.bn2(self.conv2(h))
        s = x if self.short is None else self.short(x)
        return torch.relu(h + s)


class TCN(nn.Module):
    """Dilated residual temporal conv net, global average pooling head."""

    def __init__(self, ch=64, dilations=(1, 2, 4, 8), drop=0.1):
        super().__init__()
        self.inp = nn.Conv1d(2, ch, 1)
        blocks = []
        for d in dilations:
            blocks += [
                nn.Conv1d(ch, ch, 3, padding=d, dilation=d, bias=False),
                nn.BatchNorm1d(ch), nn.ReLU(), nn.Dropout(drop),
                nn.Conv1d(ch, ch, 3, padding=d, dilation=d, bias=False),
                nn.BatchNorm1d(ch), nn.ReLU(),
            ]
        self.blocks = nn.Sequential(*blocks)
        self.head = nn.Linear(ch, 2)

    def forward(self, x):
        h = torch.relu(self.inp(x))
        h = h + self.blocks(h)  # residual over the four dilated blocks
        return self.head(h.mean(dim=-1))


class TinyTransformer(nn.Module):
    """Patch-embed the 400-step cycle to 50 tokens, 2 encoder layers."""

    def __init__(self, patch=4, dim=64, layers=2, heads=4, ff=128, drop=0.1):
        super().__init__()
        self.patch = nn.Conv1d(2, dim, patch, stride=patch)
        self.pos = nn.Parameter(torch.zeros(1, 50, dim))
        layer = nn.TransformerEncoderLayer(
            d_model=dim, nhead=heads, dim_feedforward=ff, dropout=drop,
            activation="gelu", batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, num_layers=layers,
                                         enable_nested_tensor=False)
        self.norm = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, 2)

    def forward(self, x):
        h = self.patch(x).transpose(1, 2) + self.pos  # (N, 50, dim)
        h = self.enc(h)
        return self.head(self.norm(h).mean(dim=1))


class ResNet1D(nn.Module):
    """Stem + three residual blocks, global average pooling head."""

    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv1d(2, 32, 7, stride=2, padding=3, bias=False),
            nn.BatchNorm1d(32), nn.ReLU(), nn.MaxPool1d(2))
        self.blocks = nn.Sequential(
            ResidualBlock1d(32, 64),
            ResidualBlock1d(64, 64, stride=2),
            ResidualBlock1d(64, 64, stride=2))
        self.head = nn.Linear(64, 2)

    def forward(self, x):
        h = self.blocks(self.stem(x))
        return self.head(h.mean(dim=-1))


class CNN1D(nn.Module):
    """Same architecture as the 1-D CNN in baseline.run_cnn."""

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(2, 32, 7, padding=3), nn.BatchNorm1d(32), nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(32, 64, 5, padding=2), nn.BatchNorm1d(64), nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(64, 128, 5, padding=2), nn.BatchNorm1d(128), nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(128, 128, 3, padding=1), nn.BatchNorm1d(128), nn.ReLU(),
            nn.AdaptiveAvgPool1d(1), nn.Flatten(), nn.Dropout(0.2),
            nn.Linear(128, 2),
        )

    def forward(self, x):
        return self.net(x)


BUILDERS = {"cnn_1d": CNN1D, "tcn": TCN, "transformer": TinyTransformer,
            "resnet1d": ResNet1D}


def count_params(model):
    return int(sum(p.numel() for p in model.parameters() if p.requires_grad))


# --------------------------------------------------------------- training ----
def standardise(Xtr, others):
    mu = Xtr.mean(axis=0, keepdims=True)
    sd = Xtr.std(axis=0, keepdims=True) + 1e-6

    def prep(a):
        return ((a - mu) / sd).astype(np.float32).reshape(-1, 2, 200)

    return [prep(Xtr)] + [prep(a) for a in others]


def class_weights(ytr, device):
    counts = np.bincount(ytr, minlength=2).astype(np.float64)
    w = counts.sum() / (2.0 * np.maximum(counts, 1.0))
    return torch.tensor(w, dtype=torch.float32, device=device)


def train_one(model, Xtr, ytr, Xevals, seed, epochs, bs, lr, device):
    """Train on pre-standardised arrays; return a list of probability arrays."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    lossf = nn.CrossEntropyLoss(weight=class_weights(ytr, device))
    rng = np.random.default_rng(seed)
    n = len(Xtr)
    for _epoch in range(epochs):
        model.train()
        order = rng.permutation(n)
        for i in range(0, n, bs):
            idx = order[i:i + bs]
            if len(idx) < 2:  # BatchNorm needs >1 sample
                continue
            xb = torch.from_numpy(Xtr[idx]).to(device)
            yb = torch.from_numpy(ytr[idx].astype(np.int64)).to(device)
            opt.zero_grad(set_to_none=True)
            loss = lossf(model(xb), yb)
            loss.backward()
            opt.step()
    model.eval()
    probs = []
    with torch.no_grad():
        for Xe in Xevals:
            chunks = []
            for i in range(0, len(Xe), 1024):
                xb = torch.from_numpy(Xe[i:i + 1024]).to(device)
                chunks.append(torch.softmax(model(xb), dim=1)[:, 1]
                              .cpu().numpy())
            probs.append(np.concatenate(chunks))
    return probs


def aggregate(probs_list, y):
    """Mean/std of per-seed metrics + summed confusion matrix."""
    per_seed = [baseline.evaluate(y, (p >= 0.5).astype(np.int8), p)
                for p in probs_list]
    out = {}
    for key in METRICS:
        vals = [m[key] for m in per_seed]
        out[key] = round(float(np.mean(vals)), 5)
        out[key + "_std"] = round(float(np.std(vals, ddof=1)), 5) if len(vals) > 1 else 0.0
    cm = np.zeros((2, 2), dtype=np.int64)
    for m in per_seed:
        cm += np.array([[m["confusion_matrix"]["tn"], m["confusion_matrix"]["fp"]],
                        [m["confusion_matrix"]["fn"], m["confusion_matrix"]["tp"]]])
    out["support"] = per_seed[0]["support"]
    out["confusion_matrix"] = {"tn": int(cm[0, 0]), "fp": int(cm[0, 1]),
                               "fn": int(cm[1, 0]), "tp": int(cm[1, 1])}
    out["confusion_matrix_note"] = "summed over seeds"
    return out


# ------------------------------------------------------------------ splits ---
def make_run_folds(keys, y, n_folds, seed=0):
    """Stratify runs by experiment and, inside it, by labelled good rate."""
    runs = sorted({(int(e), int(r)) for e, r in keys})
    index = {run: i for i, run in enumerate(runs)}
    run_idx = np.array([index[(int(e), int(r))] for e, r in keys])
    lab = y >= 0
    good = np.zeros(len(runs))
    total = np.zeros(len(runs))
    np.add.at(good, run_idx[lab], (y[lab] == 1).astype(np.float64))
    np.add.at(total, run_idx[lab], 1.0)
    rate = good / np.maximum(total, 1.0)

    by_exp = {}
    for i, run in enumerate(runs):
        by_exp.setdefault(run[0], []).append(i)
    fold_runs = [[] for _ in range(n_folds)]
    offset = 0
    for exp in sorted(by_exp):
        rows = sorted(by_exp[exp], key=lambda i: rate[i])
        for j, i in enumerate(rows):
            fold_runs[(j + offset) % n_folds].append(runs[i])
        offset = (offset + len(rows)) % n_folds

    folds = []
    for f in range(n_folds):
        test_runs = sorted(fold_runs[f])
        test_idx = np.array([index[run] for run in test_runs], dtype=np.int64)
        in_fold = np.isin(run_idx, test_idx)
        test_mask = in_fold & lab
        train_mask = lab & ~test_mask
        folds.append({"test_runs": [[int(e), int(r)] for e, r in test_runs],
                      "train_mask": train_mask, "test_mask": test_mask})
    return folds


# ------------------------------------------------------------------ drivers --
def env_block():
    env = {"python": sys.version.split()[0], "numpy": np.__version__,
           "torch": torch.__version__, "cuda": torch.cuda.is_available()}
    if torch.cuda.is_available():
        env["gpu"] = torch.cuda.get_device_name(0)
        env["gpu_total_mb"] = int(
            torch.cuda.get_device_properties(0).total_memory / 2 ** 20)
    return env


def save_json(path, payload):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, ensure_ascii=False)


def run_model(name, Xtr, ytr, Xva, yva, Xte, yte, seeds, epochs, bs, lr,
              device):
    """Train one architecture over several seeds (protocol A)."""
    mk = BUILDERS[name]
    Xtr, Xva, Xte = standardise(Xtr, [Xva, Xte])
    per_val, per_test, seconds, seed_f1, peak = [], [], [], [], 0
    for seed in seeds:
        model = mk().to(device)
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        t0 = time.time()
        try:
            pv, pt = train_one(model, Xtr, ytr, [Xva, Xte], seed, epochs, bs,
                               lr, device)
        except RuntimeError as exc:  # deterministic op missing on this GPU
            if "deterministic" not in str(exc).lower():
                raise
            print(f"    {name}: deterministic impl missing, retrying without "
                  f"it ({exc})", flush=True)
            torch.use_deterministic_algorithms(False)
            model = mk().to(device)
            pv, pt = train_one(model, Xtr, ytr, [Xva, Xte], seed, epochs, bs,
                               lr, device)
        seconds.append(time.time() - t0)
        if device.type == "cuda":
            peak = max(peak, int(torch.cuda.max_memory_allocated() / 2 ** 20))
        per_val.append(pv)
        per_test.append(pt)
        seed_metric = baseline.evaluate(yte, (pt >= .5).astype(np.int8), pt)
        seed_f1.append(seed_metric["macro_f1"])
        print(f"    {name} seed={seed} f1={seed_f1[-1]:.4f} "
              f"({seconds[-1]:.0f}s)", flush=True)
    return {
        "params": count_params(mk()),
        "seeds": [int(s) for s in seeds],
        "seed_f1": [round(v, 5) for v in seed_f1],
        "fit_seconds": [round(s, 1) for s in seconds],
        "fit_seconds_mean": round(float(np.mean(seconds)), 1),
        "peak_gpu_mb": peak,
        "val": aggregate(per_val, yva),
        "test": aggregate(per_test, yte),
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--quick", action="store_true",
                    help="smoke test: 1 seed, 4 epochs, 2 folds, 2 models")
    ap.add_argument("--models", default="tcn,transformer,resnet1d",
                    help="comma separated architectures for protocol A")
    ap.add_argument("--seeds", default="0,1,2,3,4")
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--skip-cv", action="store_true")
    args = ap.parse_args(argv)

    models = [m.strip() for m in args.models.split(",") if m.strip()]
    unknown = [m for m in models if m not in NEW_MODELS]
    if unknown:
        sys.exit(f"unknown models: {unknown}")
    seeds = [0] if args.quick else [int(s) for s in args.seeds.split(",")]
    epochs = 4 if args.quick else args.epochs
    folds = 2 if args.quick else args.folds
    cv_models = ["cnn_1d", "tcn"] if args.quick else ["cnn_1d"] + models

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.use_deterministic_algorithms(True)

    t_start = time.time()
    t0 = time.time()
    X, y, keys = loader.load_arrays()
    print(f"loaded X{X.shape} labels={np.bincount(y + 1, minlength=3).tolist()} "
          f"({time.time() - t0:.0f}s)", flush=True)

    results = {
        "dataset": "metal-arc-welding",
        "generated_by": "experiments/arcweld/src/deep.py",
        "config": {"protocol": "A_official_run_split", "epochs": epochs,
                   "batch_size": args.batch_size, "lr": args.lr,
                   "seeds": seeds, "threshold": 0.5,
                   "folds": folds, "quick": bool(args.quick),
                   "deterministic": device.type == "cuda"},
        "protocol_a": {},
        "run_cv": {"folds": [], "summary": {}},
        "env": env_block(),
    }

    # -------- stage 1: protocol A -------------------------------------------
    tr_m, va_m, te_m = baseline.split_A(y, keys)
    entry = {
        "train": baseline.describe_split(tr_m, y, keys),
        "val": baseline.describe_split(va_m, y, keys),
        "test": baseline.describe_split(te_m, y, keys),
        "leakage": {
            "val_run_in_train_rate": baseline.leak_rate(y, keys, va_m, tr_m),
            "test_run_in_train_rate": baseline.leak_rate(y, keys, te_m, tr_m),
        },
        "models": {},
    }
    results["protocol_a"] = entry
    print(f"[A] train={int(tr_m.sum())} val={int(va_m.sum())} "
          f"test={int(te_m.sum())}", flush=True)
    for name in models:
        print(f"  training {name} seeds={seeds} epochs={epochs}", flush=True)
        entry["models"][name] = run_model(
            name, X[tr_m], y[tr_m], X[va_m], y[va_m], X[te_m], y[te_m],
            seeds, epochs, args.batch_size, args.lr, device)
        save_json(args.out, results)

    # CNN reference from the baseline run (same env, deterministic).
    base_path = os.path.join(RESULTS_DIR, "baseline.json")
    try:
        with open(base_path, encoding="utf-8") as fh:
            ref = json.load(fh)["protocols"]["A_official_run_split"]["models"]["cnn_1d"]
        results["protocol_a"]["cnn_reference"] = {
            "source": "results/baseline.json",
            "params": count_params(CNN1D()),
            "seeds": ref["seeds"],
            "val": ref["val"], "test": ref["test"],
        }
        print(f"  cnn_reference: test macro-F1={ref['test']['macro_f1']}",
              flush=True)
    except (OSError, KeyError) as exc:
        print(f"  WARNING: cannot read CNN reference from baseline.json: {exc}",
              flush=True)
    save_json(args.out, results)

    # -------- stage 2: 5-fold run-level CV ----------------------------------
    if not args.skip_cv:
        folds_ = make_run_folds(keys, y, folds)
        for f, fold in enumerate(folds_):
            tr, te = fold["train_mask"], fold["test_mask"]
            print(f"[CV {f + 1}/{folds}] test_runs={len(fold['test_runs'])} "
                  f"train={int(tr.sum())} test={int(te.sum())}", flush=True)
            Xtr, ytr = X[tr], y[tr]
            Xte, yte = X[te], y[te]
            Xtr, Xte = standardise(Xtr, [Xte])
            fold_entry = {"fold": f + 1, "test_runs": fold["test_runs"],
                          "train_cycles": int(tr.sum()),
                          "test_cycles": int(te.sum()),
                          "models": {}}
            for name in cv_models:
                mk = BUILDERS[name]
                model = mk().to(device)
                torch.manual_seed(0)
                if device.type == "cuda":
                    torch.cuda.reset_peak_memory_stats()
                t0 = time.time()
                try:
                    (pt,) = train_one(model, Xtr, ytr, [Xte], 0, epochs,
                                      args.batch_size, args.lr, device)
                except RuntimeError as exc:
                    if "deterministic" not in str(exc).lower():
                        raise
                    torch.use_deterministic_algorithms(False)
                    model = mk().to(device)
                    (pt,) = train_one(model, Xtr, ytr, [Xte], 0, epochs,
                                      args.batch_size, args.lr, device)
                sec = time.time() - t0
                fold_entry["models"][name] = {
                    "params": count_params(mk()),
                    "fit_seconds": round(sec, 1),
                    **baseline.evaluate(yte, (pt >= 0.5).astype(np.int8), pt),
                }
                print(f"    {name}: macro-F1="
                      f"{fold_entry['models'][name]['macro_f1']:.4f} "
                      f"({sec:.0f}s)", flush=True)
            results["run_cv"]["folds"].append(fold_entry)
            save_json(args.out, results)

        for name in cv_models:
            rows = [f["models"][name] for f in results["run_cv"]["folds"]
                    if name in f["models"]]
            if not rows:
                continue
            f1s = [r["macro_f1"] for r in rows]
            bas = [r["balanced_accuracy"] for r in rows]
            results["run_cv"]["summary"][name] = {
                "folds": len(rows),
                "macro_f1_mean": round(float(np.mean(f1s)), 5),
                "macro_f1_std": round(float(np.std(f1s, ddof=1)), 5),
                "balanced_accuracy_mean": round(float(np.mean(bas)), 5),
                "balanced_accuracy_std": round(float(np.std(bas, ddof=1)), 5),
            }
        save_json(args.out, results)

    results["elapsed_seconds"] = round(time.time() - t_start, 1)
    save_json(args.out, results)
    print(f"wrote {args.out} in {results['elapsed_seconds']:.0f}s", flush=True)
    print(json.dumps(results["run_cv"]["summary"], indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
