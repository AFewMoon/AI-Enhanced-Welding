"""E2 泄漏的代价：图像级 kNN 在「同族泄漏」与「干净」两组上的准确率。

设计：
    特征  64×64 灰度缩略图（纯 numpy，无预训练权重，避免外部依赖）
    分类  在 train 的 1,619 张上做 5-NN（欧氏距离，多数投票）
    评估  valid+test 共 409 张；按「该图家族是否出现在 train」切成 leaked / clean
    附加  top-1 邻居与查询图同族的比例（检索式泄漏的直接证据）

产物：results/e2.json（含示例对，供 fig3 使用）
"""
from __future__ import annotations

import json

import numpy as np

import common as C

SIZE = 64
K = 5


def build_features(split: str) -> tuple[np.ndarray, np.ndarray, list[str], list[str]]:
    names = C.list_images(split)
    feats, labels, fams = [], [], []
    for name in names:
        boxes = C.read_yolo(split, name)
        label = C.image_label(boxes) if boxes is not None else None
        feats.append(C.load_gray(C.image_path(split, name), SIZE).ravel())
        labels.append(-1 if label is None else label)
        fams.append(C.family(name))
    return (
        np.asarray(feats, dtype=np.float32),
        np.asarray(labels, dtype=int),
        names,
        fams,
    )


def knn_predict(
    train_x: np.ndarray, train_y: np.ndarray, query_x: np.ndarray, k: int = K
) -> tuple[np.ndarray, np.ndarray]:
    """返回 (预测类别, 最近邻距离)。不做归一化，灰度值本身可比。"""
    train_norm = (train_x**2).sum(axis=1)[None, :]
    query_norm = (query_x**2).sum(axis=1)[:, None]
    dist = query_norm + train_norm - 2.0 * query_x @ train_x.T
    order = np.argsort(dist, axis=1)[:, :k]
    votes = train_y[order]
    pred = np.array(
        [np.bincount(row[row >= 0], minlength=len(C.CLASS_NAMES)).argmax() for row in votes]
    )
    return pred, dist[np.arange(len(query_x)), order[:, 0]]


def accuracy(pred: np.ndarray, truth: np.ndarray) -> float:
    mask = truth >= 0
    return float((pred[mask] == truth[mask]).mean()) if mask.any() else float("nan")


def main() -> None:
    C.ensure_dirs()
    train_x, train_y, train_names, train_fams = build_features("train")
    train_fams_arr = np.asarray(train_fams)

    report = {
        "features": f"{SIZE}x{SIZE} gray",
        "k": K,
        "train": {"images": int(len(train_x)), "class_counts": np.bincount(train_y).tolist()},
        "splits": {},
        "pairs": [],
    }

    for split in ("valid", "test"):
        x, y, names, fams = build_features(split)
        pred, nearest = knn_predict(train_x, train_y, x)
        fams = np.asarray(fams)
        leaked = np.array([f in set(train_fams) for f in fams])
        top1 = np.argsort(
            ((x**2).sum(axis=1)[:, None] + (train_x**2).sum(axis=1)[None, :] - 2 * x @ train_x.T),
            axis=1,
        )[:, 0]
        same_family_top1 = float((train_fams_arr[top1] == fams).mean())
        per_class = {}
        for cls in range(len(C.CLASS_NAMES)):
            mask = y == cls
            per_class[C.CLASS_NAMES[cls]] = {
                "support": int(mask.sum()),
                "recall": round(accuracy(pred[mask], y[mask]), 4),
            }
        report["splits"][split] = {
            "images": int(len(x)),
            "accuracy_all": round(accuracy(pred, y), 4),
            "accuracy_leaked": round(accuracy(pred[leaked], y[leaked]), 4),
            "accuracy_clean": round(accuracy(pred[~leaked], y[~leaked]), 4),
            "n_leaked": int(leaked.sum()),
            "n_clean": int((~leaked).sum()),
            "same_family_top1": round(same_family_top1, 4),
            "nearest_distance_median": {
                "leaked": round(float(np.median(nearest[leaked])), 2),
                "clean": round(float(np.median(nearest[~leaked])), 2),
            },
            "per_class": per_class,
        }
        # 3 个泄漏示例对：查询图 + 最近的 train 同族图
        leaked_idx = np.where(leaked)[0][:3]
        for idx in leaked_idx:
            neighbor = int(top1[idx])
            report["pairs"].append(
                {
                    "split": split,
                    "query": names[int(idx)],
                    "query_label": C.CLASS_NAMES[int(y[idx])],
                    "mate": train_names[neighbor],
                    "mate_label": C.CLASS_NAMES[int(train_y[neighbor])],
                    "same_family": bool(train_fams_arr[neighbor] == fams[idx]),
                }
            )

    (C.RESULTS / "e2.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    for split, value in report["splits"].items():
        print(
            f"{split}: all={value['accuracy_all']} leaked={value['accuracy_leaked']} "
            f"(n={value['n_leaked']}) clean={value['accuracy_clean']} "
            f"(n={value['n_clean']}) same_fam_top1={value['same_family_top1']}"
        )


if __name__ == "__main__":
    main()
