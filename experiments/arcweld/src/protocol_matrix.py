"""E5：Metal Arc Welding 协议矩阵（CPU 基线部分）。

内容：
1) 同一 5 折 run-level CV（与 deep.py 完全相同的折）上的 logreg / HGB —— 现有 deep.py 的 CV 只覆盖深度模型；
2) 重复的协议 A（run 级划分）：5 次不同的 run→train/valid/test 分配（8/8，按 experiment 分层），logreg / HGB；
3) 可选：把 baseline 的协议 B（随机 cycle 划分）从 baseline.json 读入汇总，输出协议矩阵。

深度模型的重复划分（GPU）在 deep_repeats.py 单独跑，避免与此处 CPU 任务互抢。
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import baseline  # noqa: E402
import deep  # noqa: E402
import loader  # noqa: E402

RESULTS_DIR = os.path.join(loader.ROOT, "experiments", "arcweld", "results")
OUT = os.path.join(RESULTS_DIR, "protocol_matrix_cpu.json")


def save(obj):
    os.makedirs(RESULTS_DIR, exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=2, ensure_ascii=False)


def _quota(n_e: int, total: int) -> int:
    return int(round(total * n_e))


def make_run_split(keys, y, seed: int, n_val: int = 8, n_test: int = 8):
    """按 experiment 分层的 run 级 80/10/10 划分（大小与官方 52/8/8 一致）。"""
    rng = np.random.default_rng(seed)
    run_exp = {}
    for (e, r) in {tuple(int(v) for v in k) for k in keys}:
        run_exp[(e, r)] = int(e)
    exps = sorted(set(run_exp.values()))
    by_exp = {e: sorted([r for r in run_exp if run_exp[r] == e]) for e in exps}
    total_runs = sum(len(v) for v in by_exp.values())
    # 配额（最大余数法凑满 n_val / n_test）
    def alloc(total):
        raw = {e: total * len(by_exp[e]) / total_runs for e in exps}
        base = {e: int(np.floor(raw[e])) for e in exps}
        rem = total - sum(base.values())
        for e in sorted(exps, key=lambda e: raw[e] - base[e], reverse=True)[:rem]:
            base[e] += 1
        return base
    qv, qt = alloc(n_val), alloc(n_test)
    val_runs, test_runs = set(), set()
    for e in exps:
        runs = list(by_exp[e])
        rng.shuffle(runs)
        need_v, need_t = qv[e], qt[e]
        if need_v + need_t > len(runs):
            need_v = min(need_v, len(runs) // 2)
            need_t = min(need_t, len(runs) - need_v)
        val_runs.update(runs[:need_v])
        test_runs.update(runs[need_v:need_v + need_t])
    rk = [tuple(int(v) for v in k) for k in keys]
    lab = y >= 0
    vm = np.array([k in val_runs for k in rk]) & lab
    tm = np.array([k in test_runs for k in rk]) & lab
    trm = lab & ~vm & ~tm
    assert not (val_runs & test_runs)
    assert not (val_runs & {rk[i] for i in np.flatnonzero(trm)})
    return trm, vm, tm, sorted(val_runs), sorted(test_runs)


def eval_tabular(name, Xtr, ytr, Xte, yte, seed=0):
    if name == "logreg":
        out = baseline.run_logreg(Xtr, ytr, Xtr[:2], ytr[:2], Xte, yte, seed=seed)
        # run_logreg 的 val 仅用于阈值，这里不用；返回 test
        return out["test"]
    if name == "hist_gbdt":
        out = baseline.run_hgb(Xtr, ytr, Xtr[:2], ytr[:2], Xte, yte, seed=seed)
        return out["test"]
    raise ValueError(name)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=["cv", "repeated", "both"], default="both")
    ap.add_argument("--n-splits", type=int, default=5)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--models", default="logreg,hist_gbdt")
    args = ap.parse_args()
    models = [m.strip() for m in args.models.split(",") if m.strip()]

    X, y, keys = loader.load_arrays()
    lab = y >= 0
    out = {
        "dataset": "metal-arc-welding",
        "generated_by": "experiments/arcweld/src/protocol_matrix.py",
        "config": {"models": models, "folds": args.folds, "n_splits": args.n_splits},
        "part": args.part,
    }
    if os.path.exists(OUT):
        try:
            with open(OUT, encoding="utf-8") as fh:
                old = json.load(fh)
            if old.get("config") == out["config"]:
                out = old
                out["part"] = args.part
        except Exception:
            pass

    if args.part in ("cv", "both"):
        t0 = time.time()
        folds_ = deep.make_run_folds(keys, y, args.folds, seed=0)
        cv = {"folds": [], "summary": {}}
        for f, fold in enumerate(folds_):
            tr, te = fold["train_mask"], fold["test_mask"]
            entry = {"fold": f + 1, "test_runs": fold["test_runs"],
                     "train_cycles": int(tr.sum()), "test_cycles": int(te.sum()),
                     "models": {}}
            for m in models:
                tm = time.time()
                res = eval_tabular(m, X[tr], y[tr], X[te], y[te], seed=0)
                entry["models"][m] = {
                    "macro_f1": round(float(res["macro_f1"]), 5),
                    "balanced_accuracy": round(float(res["balanced_accuracy"]), 5),
                    "seconds": round(time.time() - tm, 1),
                }
                print(f"[CV fold {f+1}/{args.folds}] {m} macro-F1={res['macro_f1']:.4f} "
                      f"bal_acc={res['balanced_accuracy']:.4f} ({time.time()-tm:.0f}s)", flush=True)
            cv["folds"].append(entry)
            out["cv_run5"] = cv
            out["cv_run5"]["elapsed_seconds"] = round(time.time() - t0, 1)
            save(out)
        for m in models:
            vals = [f["models"][m]["macro_f1"] for f in cv["folds"]]
            bas = [f["models"][m]["balanced_accuracy"] for f in cv["folds"]]
            cv["summary"][m] = {
                "folds": len(vals),
                "macro_f1_mean": round(float(np.mean(vals)), 5),
                "macro_f1_std": round(float(np.std(vals, ddof=1)), 5),
                "balanced_accuracy_mean": round(float(np.mean(bas)), 5),
                "balanced_accuracy_std": round(float(np.std(bas, ddof=1)), 5),
            }
        out["cv_run5"] = cv
        save(out)
        print("CV summary:", json.dumps(cv["summary"], indent=2), flush=True)

    if args.part in ("repeated", "both"):
        t0 = time.time()
        rep = {"splits": []}
        for s in range(args.n_splits):
            seed = 100 + s
            trm, vm, tm, val_runs, test_runs = make_run_split(keys, y, seed)
            sp = {"split_id": seed, "val_runs": val_runs, "test_runs": test_runs,
                  "train_cycles": int(trm.sum()), "val_cycles": int(vm.sum()),
                  "test_cycles": int(tm.sum()), "models": {}}
            for m in models:
                tt = time.time()
                res = eval_tabular(m, X[trm], y[trm], X[tm], y[tm], seed=seed)
                sp["models"][m] = {
                    "macro_f1": round(float(res["macro_f1"]), 5),
                    "balanced_accuracy": round(float(res["balanced_accuracy"]), 5),
                    "seconds": round(time.time() - tt, 1),
                }
                print(f"[rep-A split {s+1}/{args.n_splits} seed={seed}] {m} "
                      f"macro-F1={res['macro_f1']:.4f} ({time.time()-tt:.0f}s)", flush=True)
            rep["splits"].append(sp)
            out["repeat_run_splits"] = rep
            out["repeat_run_splits"]["elapsed_seconds"] = round(time.time() - t0, 1)
            save(out)
        for m in models:
            vals = [sp["models"][m]["macro_f1"] for sp in rep["splits"]]
            bas = [sp["models"][m]["balanced_accuracy"] for sp in rep["splits"]]
            rep.setdefault("summary", {})[m] = {
                "n_splits": len(vals),
                "macro_f1_mean": round(float(np.mean(vals)), 5),
                "macro_f1_std": round(float(np.std(vals, ddof=1)), 5),
                "macro_f1_min": round(float(np.min(vals)), 5),
                "macro_f1_max": round(float(np.max(vals)), 5),
                "balanced_accuracy_mean": round(float(np.mean(bas)), 5),
            }
        out["repeat_run_splits"] = rep
        save(out)
        print("repeat-A summary:", json.dumps(rep["summary"], indent=2), flush=True)
    print("wrote", OUT)


if __name__ == "__main__":
    main()