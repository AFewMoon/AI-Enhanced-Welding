"""E4：RIAWELC 分类反事实 —— 官方随机划分 vs 底片（radiograph）分组不相交划分。

特征：冻结 ResNet-18（ImageNet-1K）512 维；探针：多分类 LogisticRegression
(class_weight='balanced', C=1.0, max_iter=3000, 标准化仅用训练折)。
线性探针由 lbfgs 求解为确定性最优（无随机初始化）；重复性来自组级划分种子
（radiograph / plate 各 3 个种子 × 5 折）。

协议：
  official              官方 train→test（E1 发现 2,443 张 test 全部与 train 字节相同）
  radiograph_grouped5   按底片曝光 family 分组 5 折（3 个划分种子）
  plate_grouped5        按试板 plate 分组 5 折（3 个划分种子）
指标：accuracy / macro-F1 / balanced accuracy / macro PR-AUC（one-vs-rest）；bootstrap 95% CI
按 family 簇重采样（400 次）。输出 results/probe.json + results/E4_SUMMARY.md。
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, balanced_accuracy_score,
                             confusion_matrix, f1_score)
from sklearn.preprocessing import StandardScaler, label_binarize

HERE = Path(__file__).resolve().parent
RES = HERE.parent / "results"
CLASSES = ["CR", "LP", "ND", "PO"]  # alphabetical, matches np.unique
SPLIT_SEEDS = [0, 1, 2]


def metrics(y_true, y_pred, proba=None, labels=CLASSES):
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    per_cls = {}
    for i, c in enumerate(labels):
        tp = cm[i, i]
        fn = cm[i, :].sum() - tp
        fp = cm[:, i].sum() - tp
        rec = tp / max(1, tp + fn)
        prec = tp / max(1, tp + fp)
        per_cls[c] = {"recall": round(float(rec), 4), "precision": round(float(prec), 4),
                      "n": int(cm[i, :].sum())}
    out = {
        "n": int(len(y_true)),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "macro_f1": round(float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)), 4),
        "balanced_accuracy": round(float(balanced_accuracy_score(y_true, y_pred)), 4),
        "per_class": per_cls,
        "confusion": {labels[i]: {labels[j]: int(cm[i, j]) for j in range(len(labels))}
                      for i in range(len(labels))},
    }
    if proba is not None:
        yb = label_binarize(y_true, classes=labels)
        aps = [average_precision_score(yb[:, i], proba[:, i]) for i in range(len(labels))]
        out["macro_pr_auc"] = round(float(np.mean(aps)), 4)
        out["per_class_pr_auc"] = {labels[i]: round(float(aps[i]), 4) for i in range(len(labels))}
    return out


def cluster_bootstrap(y_true, y_pred, clusters, proba=None, n_boot=400, seed=0):
    """按簇（底片）重采样，返回 accuracy / macro_f1（/ macro PR-AUC）的 95% 百分位 CI。"""
    rng = np.random.default_rng(seed)
    uniq = np.unique(clusters)
    idx_by = {u: np.flatnonzero(clusters == u) for u in uniq}
    accs, f1s, aps = [], [], []
    for _ in range(n_boot):
        pick = rng.choice(uniq, size=len(uniq), replace=True)
        idx = np.concatenate([idx_by[u] for u in pick])
        yt, yp = y_true[idx], y_pred[idx]
        accs.append(accuracy_score(yt, yp))
        f1s.append(f1_score(yt, yp, labels=CLASSES, average="macro", zero_division=0))
        if proba is not None:
            yb = label_binarize(yt, classes=CLASSES)
            if yb.shape[1] == len(CLASSES):
                aps.append(np.mean([average_precision_score(yb[:, i], proba[idx, i])
                                    for i in range(len(CLASSES))]))
    def ci(a):
        return [round(float(np.percentile(a, 2.5)), 4), round(float(np.percentile(a, 97.5)), 4)]
    out = {"n_clusters": int(len(uniq)), "n_boot": n_boot,
           "accuracy_ci95": ci(accs), "macro_f1_ci95": ci(f1s)}
    if aps:
        out["macro_pr_auc_ci95"] = ci(aps)
    return out


def fit_probe(Xtr, ytr, Xte):
    sc = StandardScaler()
    Xtr_s = sc.fit_transform(Xtr)
    Xte_s = sc.transform(Xte)
    clf = LogisticRegression(max_iter=3000, C=1.0, class_weight="balanced", random_state=0)
    clf.fit(Xtr_s, ytr)
    proba = clf.predict_proba(Xte_s)
    cols = [list(clf.classes_).index(c) for c in CLASSES]
    return clf.predict(Xte_s), proba[:, cols], clf


def make_group_folds(groups, n_folds=5, seed=0):
    """按组大小做随机贪心均衡的组级 K 折：最大组先分到当前图数最少的折。"""
    rng = np.random.default_rng(seed)
    uniq, counts = np.unique(groups, return_counts=True)
    order = np.argsort(-counts)
    fold_load = [0] * n_folds
    fold_of = {}
    for i in order:
        g = uniq[i]
        loads = np.array(fold_load, dtype=float)
        cand = np.flatnonzero(loads == loads.min())
        f = int(rng.choice(cand))
        fold_of[g] = f
        fold_load[f] += int(counts[i])
    return np.array([fold_of[g] for g in groups], dtype=int)


def grouped_cv(X, y, groups, n_folds=5, seed=0):
    fold_id = make_group_folds(groups, n_folds=n_folds, seed=seed)
    oof = np.empty(len(y), dtype=object)
    oof_proba = np.zeros((len(y), len(CLASSES)), dtype=np.float32)
    folds = []
    for f in range(n_folds):
        te = fold_id == f
        tr = ~te
        t0 = time.time()
        pred, proba, _ = fit_probe(X[tr], y[tr], X[te])
        oof[te] = pred
        oof_proba[te] = proba
        m = metrics(y[te], pred, proba)
        m.update({"fold": f + 1, "train_n": int(tr.sum()), "test_n": int(te.sum()),
                  "test_groups": int(len(np.unique(groups[te]))),
                  "train_groups": int(len(np.unique(groups[tr]))),
                  "group_overlap": int(len(set(groups[te]) & set(groups[tr]))),
                  "seconds": round(time.time() - t0, 1)})
        folds.append(m)
        print(f"  [grouped seed={seed} fold {f+1}/{n_folds}] acc={m['accuracy']:.4f} "
              f"f1={m['macro_f1']:.4f} pr_auc={m['macro_pr_auc']:.4f} n={m['test_n']} "
              f"groups={m['test_groups']} overlap={m['group_overlap']} ({m['seconds']:.0f}s)", flush=True)
    pooled = metrics(y, oof, oof_proba)
    accs = [x["accuracy"] for x in folds]
    f1s = [x["macro_f1"] for x in folds]
    aps = [x["macro_pr_auc"] for x in folds]
    return {
        "seed": seed,
        "pooled_oof": pooled,
        "folds": folds,
        "fold_mean": {"accuracy": round(float(np.mean(accs)), 4), "accuracy_std": round(float(np.std(accs, ddof=1)), 4),
                      "macro_f1": round(float(np.mean(f1s)), 4), "macro_f1_std": round(float(np.std(f1s, ddof=1)), 4),
                      "macro_pr_auc": round(float(np.mean(aps)), 4), "macro_pr_auc_std": round(float(np.std(aps, ddof=1)), 4)},
        "bootstrap_pooled_oof": cluster_bootstrap(y, oof, groups, oof_proba),
    }


def run_protocol(X, y, groups, n_folds=5, seeds=SPLIT_SEEDS):
    runs = []
    for sd in seeds:
        print(f"[grouped CV seed={sd}]", flush=True)
        runs.append(grouped_cv(X, y, groups, n_folds=n_folds, seed=sd))
    keys = ("accuracy", "macro_f1", "balanced_accuracy", "macro_pr_auc")
    summary = {"n_seeds": len(runs), "seeds": list(seeds), "pooled_oof": {}}
    for k in keys:
        vals = [r["pooled_oof"][k] for r in runs]
        summary["pooled_oof"][k] = {"mean": round(float(np.mean(vals)), 4), "std": round(float(np.std(vals, ddof=1)), 4),
                                    "min": round(float(np.min(vals)), 4), "max": round(float(np.max(vals)), 4)}
    return {"runs": runs, "summary": summary}


def main():
    npz = np.load(RES / "features_resnet18.npz", allow_pickle=True)
    X = npz["X"].astype(np.float32)
    y = npz["y"].astype(str)
    split = npz["split"].astype(str)
    stem = npz["stem"].astype(str)
    plate = npz["plate"].astype(str)
    print(f"loaded X{X.shape} classes={dict(zip(*np.unique(y, return_counts=True)))}", flush=True)

    out = {"dataset": "RIAWELC", "backbone": "resnet18_imagenet1k_frozen",
           "probe": "LogisticRegression(class_weight=balanced,C=1,StandardScaler,lbfgs)",
           "n": int(len(y)), "classes": CLASSES,
           "split_seeds": SPLIT_SEEDS, "protocols": {}}

    # ---------------- official split ----------------
    tr, va, te = split == "train", split == "valid", split == "test"
    t0 = time.time()
    pred_te, proba_te, _ = fit_probe(X[tr], y[tr], X[te])
    m_te = metrics(y[te], pred_te, proba_te)
    m_te["bootstrap"] = cluster_bootstrap(y[te], pred_te, stem[te], proba_te)
    m_te["seconds"] = round(time.time() - t0, 1)
    pred_va, proba_va, _ = fit_probe(X[tr], y[tr], X[va])
    m_va = metrics(y[va], pred_va, proba_va)
    m_va["bootstrap"] = cluster_bootstrap(y[va], pred_va, stem[va], proba_va)
    out["protocols"]["official"] = {
        "train_n": int(tr.sum()), "valid": m_va, "test": m_te,
        "note": "official test 2,443 张在 E1 中 100% 与 train 字节相同（精确重复）；该分数不代表泛化。",
    }
    print("[official] test acc=%.4f macro_f1=%.4f pr_auc=%.4f | valid acc=%.4f" % (
        m_te["accuracy"], m_te["macro_f1"], m_te["macro_pr_auc"], m_va["accuracy"]), flush=True)

    # ---------------- radiograph-grouped 5-fold ----------------
    print("[radiograph_grouped5]", flush=True)
    rg = run_protocol(X, y, stem)
    out["protocols"]["radiograph_grouped5"] = rg
    s = rg["summary"]["pooled_oof"]
    print("[radiograph_grouped5] pooled OOF acc=%.4f±%.4f macro_f1=%.4f±%.4f pr_auc=%.4f±%.4f" % (
        s["accuracy"]["mean"], s["accuracy"]["std"], s["macro_f1"]["mean"], s["macro_f1"]["std"],
        s["macro_pr_auc"]["mean"], s["macro_pr_auc"]["std"]), flush=True)

    # ---------------- plate-grouped 5-fold ----------------
    print("[plate_grouped5]", flush=True)
    pg = run_protocol(X, y, plate)
    out["protocols"]["plate_grouped5"] = pg
    s2 = pg["summary"]["pooled_oof"]
    print("[plate_grouped5] pooled OOF acc=%.4f±%.4f macro_f1=%.4f±%.4f pr_auc=%.4f±%.4f" % (
        s2["accuracy"]["mean"], s2["accuracy"]["std"], s2["macro_f1"]["mean"], s2["macro_f1"]["std"],
        s2["macro_pr_auc"]["mean"], s2["macro_pr_auc"]["std"]), flush=True)

    # ---------------- 对照差值 ----------------
    r0 = rg["runs"][0]; p0 = pg["runs"][0]
    out["deltas"] = {
        "official_minus_radiograph_grouped5": {
            "seed0": {"accuracy": round(m_te["accuracy"] - r0["pooled_oof"]["accuracy"], 4),
                      "macro_f1": round(m_te["macro_f1"] - r0["pooled_oof"]["macro_f1"], 4),
                      "macro_pr_auc": round(m_te["macro_pr_auc"] - r0["pooled_oof"]["macro_pr_auc"], 4)},
            "mean_3seeds": {"accuracy": round(m_te["accuracy"] - s["accuracy"]["mean"], 4),
                            "macro_f1": round(m_te["macro_f1"] - s["macro_f1"]["mean"], 4),
                            "macro_pr_auc": round(m_te["macro_pr_auc"] - s["macro_pr_auc"]["mean"], 4)},
        },
        "official_minus_plate_grouped5": {
            "seed0": {"accuracy": round(m_te["accuracy"] - p0["pooled_oof"]["accuracy"], 4),
                      "macro_f1": round(m_te["macro_f1"] - p0["pooled_oof"]["macro_f1"], 4),
                      "macro_pr_auc": round(m_te["macro_pr_auc"] - p0["pooled_oof"]["macro_pr_auc"], 4)},
            "mean_3seeds": {"accuracy": round(m_te["accuracy"] - s2["accuracy"]["mean"], 4),
                            "macro_f1": round(m_te["macro_f1"] - s2["macro_f1"]["mean"], 4),
                            "macro_pr_auc": round(m_te["macro_pr_auc"] - s2["macro_pr_auc"]["mean"], 4)},
        },
    }
    (RES / "probe.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")

    # ---------------- summary md ----------------
    def row(name, m):
        return (f"| {name} | {m['accuracy']*100:.1f} | {m['macro_f1']*100:.1f} | "
                f"{m['balanced_accuracy']*100:.1f} | {m['macro_pr_auc']*100:.1f} | " +
                " / ".join(f"{m['per_class'][c]['recall']*100:.1f}" for c in ["CR", "LP", "ND", "PO"]) + " |")
    def fmt(mean, std):
        return f"{mean*100:.1f}±{std*100:.1f}"
    L = ["# E4 — RIAWELC 分类反事实（ResNet-18 冻结特征 + 线性探针）", "",
         f"- N = {len(y):,}；official train {int(tr.sum()):,} / valid {int(va.sum()):,} / test {int(te.sum()):,}",
         "- 指标：accuracy / macro-F1 / balanced accuracy / macro PR-AUC（均 %）；末列各类召回 CR / LP / ND / PO（%）",
         f"- 组级协议重复 {len(SPLIT_SEEDS)} 个划分种子（{SPLIT_SEEDS}）× 5 折；线性探针 lbfgs 确定性最优，无初始化种子方差。", "",
         "| 协议 | Acc | Macro-F1 | BalAcc | PR-AUC | 各类召回 |", "|---|---:|---:|---:|---:|---|",
         row("official → test", m_te), row("official → valid", m_va),
         row("radiograph-grouped 5 折（seed0 pooled OOF）", r0["pooled_oof"]),
         row("plate-grouped 5 折（seed0 pooled OOF）", p0["pooled_oof"]), "",
         "3 个划分种子下 pooled OOF 的均值±sd：", "",
         "| 协议 | Acc | Macro-F1 | BalAcc | PR-AUC |", "|---|---:|---:|---:|---:|",
         "| radiograph-grouped 5 折 | " + " | ".join(fmt(s[k]["mean"], s[k]["std"]) for k in ("accuracy", "macro_f1", "balanced_accuracy", "macro_pr_auc")) + " |",
         "| plate-grouped 5 折 | " + " | ".join(fmt(s2[k]["mean"], s2[k]["std"]) for k in ("accuracy", "macro_f1", "balanced_accuracy", "macro_pr_auc")) + " |", "",
         f"- Δ（official − radiograph-grouped，3 seed 均值）：Acc **{out['deltas']['official_minus_radiograph_grouped5']['mean_3seeds']['accuracy']*100:+.1f} pp**，"
         f"Macro-F1 **{out['deltas']['official_minus_radiograph_grouped5']['mean_3seeds']['macro_f1']*100:+.1f} pp**，"
         f"PR-AUC **{out['deltas']['official_minus_radiograph_grouped5']['mean_3seeds']['macro_pr_auc']*100:+.1f} pp**",
         f"- Δ（official − plate-grouped，3 seed 均值）：Acc **{out['deltas']['official_minus_plate_grouped5']['mean_3seeds']['accuracy']*100:+.1f} pp**，"
         f"Macro-F1 **{out['deltas']['official_minus_plate_grouped5']['mean_3seeds']['macro_f1']*100:+.1f} pp**，"
         f"PR-AUC **{out['deltas']['official_minus_plate_grouped5']['mean_3seeds']['macro_pr_auc']*100:+.1f} pp**",
         f"- official test Acc 95% CI（底片簇 bootstrap）：{m_te['bootstrap']['accuracy_ci95']}",
         f"- radiograph-grouped（seed0）Acc 95% CI：{r0['bootstrap_pooled_oof']['accuracy_ci95']}，Macro-F1 95% CI：{r0['bootstrap_pooled_oof']['macro_f1_ci95']}，PR-AUC 95% CI：{r0['bootstrap_pooled_oof'].get('macro_pr_auc_ci95')}",
         f"- plate-grouped（seed0）Acc 95% CI：{p0['bootstrap_pooled_oof']['accuracy_ci95']}",
         ""]
    (RES / "E4_SUMMARY.md").write_text("\n".join(L), encoding="utf-8")
    print("wrote", RES / "probe.json", flush=True)


if __name__ == "__main__":
    main()