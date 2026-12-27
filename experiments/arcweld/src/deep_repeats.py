"""E5（GPU 部分）：深度模型在重复 run 级划分 + 随机 cycle 划分（协议 B）上的表现。

- repeated：5 次替代 run 级划分（seed 100..104，与 protocol_matrix.py 的 CPU 部分
  完全同一组划分），4 个架构（cnn_1d/tcn/transformer/resnet1d）× 1 个训练种子；
- protocol_b：baseline 的随机 cycle 划分（seed 0，与 baseline.json / deep.json 同
  一定义），tcn/transformer/resnet1d（cnn_1d 已在 baseline.json 里）。

输出 results/protocol_matrix_deep.json，逐项落盘、可断点续跑。
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import baseline  # noqa: E402
import deep  # noqa: E402
import loader  # noqa: E402
import protocol_matrix  # noqa: E402

import torch  # noqa: E402

RESULTS_DIR = os.path.join(loader.ROOT, "experiments", "arcweld", "results")
OUT = os.path.join(RESULTS_DIR, "protocol_matrix_deep.json")
ALL = ("cnn_1d", "tcn", "transformer", "resnet1d")


def save(obj):
    os.makedirs(RESULTS_DIR, exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=2, ensure_ascii=False)


def fit_eval(name, Xtr, ytr, Xevals, yevals, seed, epochs, device):
    mk = deep.BUILDERS[name]
    Xtr_s, *Xeval_s = deep.standardise(Xtr, Xevals)
    model = mk().to(device)
    torch.manual_seed(seed)
    t0 = time.time()
    try:
        probs = deep.train_one(model, Xtr_s, ytr, Xeval_s, seed, epochs, 256,
                               1e-3, device)
    except RuntimeError as exc:
        if "deterministic" not in str(exc).lower():
            raise
        torch.use_deterministic_algorithms(False)
        model = mk().to(device)
        probs = deep.train_one(model, Xtr_s, ytr, Xeval_s, seed, epochs, 256,
                               1e-3, device)
    sec = time.time() - t0
    out = {}
    for ev, ye, p in zip(Xevals, yevals, probs):
        out.update(baseline.evaluate(ye, (p >= 0.5).astype(np.int8), p))
    return out, sec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=["repeated", "protocol_b", "both"], default="repeated")
    ap.add_argument("--models", default=",".join(ALL))
    ap.add_argument("--n-splits", type=int, default=5)
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--b-seeds", default="0")
    args = ap.parse_args()
    models = [m.strip() for m in args.models.split(",") if m.strip()]
    assert all(m in ALL for m in models)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.use_deterministic_algorithms(True)

    X, y, keys = loader.load_arrays()
    if os.path.exists(OUT):
        with open(OUT, encoding="utf-8") as fh:
            out = json.load(fh)
    else:
        out = {"dataset": "metal-arc-welding",
               "generated_by": "experiments/arcweld/src/deep_repeats.py",
               "config": {"epochs": args.epochs, "batch_size": 256, "lr": 1e-3,
                          "threshold": 0.5, "n_splits": args.n_splits,
                          "b_seeds": args.b_seeds},
               "repeated_run_splits": {"splits": []}, "protocol_b": {}}
    out["config"] = {"epochs": args.epochs, "batch_size": 256, "lr": 1e-3,
                     "threshold": 0.5, "n_splits": args.n_splits,
                     "b_seeds": args.b_seeds}

    if args.part in ("repeated", "both"):
        rep = out.setdefault("repeated_run_splits", {"splits": []})
        for s in range(args.n_splits):
            seed = 100 + s
            trm, vm, tm, val_runs, test_runs = protocol_matrix.make_run_split(keys, y, seed)
            while len(rep["splits"]) <= s:
                rep["splits"].append({"split_id": seed, "val_runs": [list(r) for r in val_runs],
                                      "test_runs": [list(r) for r in test_runs], "models": {}})
            sp = rep["splits"][s]
            sp.setdefault("models", {})
            sp.update({"split_id": seed,
                       "val_runs": [list(r) for r in val_runs],
                       "test_runs": [list(r) for r in test_runs],
                       "train_cycles": int(trm.sum()), "val_cycles": int(vm.sum()),
                       "test_cycles": int(tm.sum()),
                       "leak_test_run_in_train": baseline.leak_rate(y, keys, tm, trm)})
            for name in models:
                if name in sp["models"]:
                    print(f"[rep-A split {s+1}/{args.n_splits} seed={seed}] {name} cached "
                          f"f1={sp['models'][name]['macro_f1']:.4f}", flush=True)
                    continue
                res, sec = fit_eval(name, X[trm], y[trm], [X[tm]], [y[tm]], 0,
                                    args.epochs, device)
                sp["models"][name] = {"macro_f1": res["macro_f1"],
                                      "balanced_accuracy": res["balanced_accuracy"],
                                      "fit_seconds": round(sec, 1),
                                      "seed": 0}
                print(f"[rep-A split {s+1}/{args.n_splits} seed={seed}] {name} "
                      f"f1={res['macro_f1']:.4f} ba={res['balanced_accuracy']:.4f} "
                      f"({sec:.0f}s)", flush=True)
                save(out)
            rep["summary"] = {}
            for name in ALL:
                rows = [x["models"][name] for x in rep["splits"]
                        if name in x.get("models", {})]
                if rows:
                    rep["summary"][name] = {
                        "n_splits": len(rows),
                        "macro_f1_mean": round(float(np.mean([r["macro_f1"] for r in rows])), 5),
                        "macro_f1_std": round(float(np.std([r["macro_f1"] for r in rows], ddof=1)), 5),
                        "balanced_accuracy_mean": round(float(np.mean([r["balanced_accuracy"] for r in rows])), 5),
                    }
            out["repeated_run_splits"] = rep
            save(out)

    if args.part in ("protocol_b", "both"):
        bseeds = [int(v) for v in args.b_seeds.split(",")]
        trm, vam, tm = baseline.split_B(y, seed=0)
        entry = out.setdefault("protocol_b", {})
        entry.update({
            "train": baseline.describe_split(trm, y, keys),
            "val": baseline.describe_split(vam, y, keys),
            "test": baseline.describe_split(tm, y, keys),
            "leakage": {"val_run_in_train_rate": baseline.leak_rate(y, keys, vam, trm),
                        "test_run_in_train_rate": baseline.leak_rate(y, keys, tm, trm)},
            "models": entry.get("models", {}),
        })
        for name in [m for m in models if m != "cnn_1d"]:
            if name in entry["models"] and entry["models"][name].get("seeds") == bseeds:
                print(f"[protocol_b] {name} cached f1={entry['models'][name]['test']['macro_f1']:.4f}", flush=True)
                continue
            mk = deep.BUILDERS[name]
            Xtr_s, Xte_s = deep.standardise(X[trm], [X[tm]])
            probs, secs = [], []
            for sd in bseeds:
                model = mk().to(device)
                torch.manual_seed(sd)
                t0 = time.time()
                try:
                    (p,) = deep.train_one(model, Xtr_s, y[trm], [Xte_s], sd, args.epochs,
                                          256, 1e-3, device)
                except RuntimeError as exc:
                    if "deterministic" not in str(exc).lower():
                        raise
                    torch.use_deterministic_algorithms(False)
                    model = mk().to(device)
                    (p,) = deep.train_one(model, Xtr_s, y[trm], [Xte_s], sd, args.epochs,
                                          256, 1e-3, device)
                probs.append(p)
                secs.append(round(time.time() - t0, 1))
                print(f"[protocol_b] {name} seed={sd} f1={baseline.evaluate(y[tm], (p>=.5).astype(np.int8), p)['macro_f1']:.4f} ({secs[-1]:.0f}s)", flush=True)
                agg = deep.aggregate(probs, y[tm])
                entry["models"][name] = {"params": deep.count_params(mk()), "seeds": bseeds,
                                         "fit_seconds": secs, "test": agg,
                                         "seeds_done": bseeds[:len(probs)]}
                save(out)
            out["protocol_b"] = entry
            save(out)

    out["elapsed_note"] = "incremental save"
    save(out)
    print("wrote", OUT, flush=True)


if __name__ == "__main__":
    main()