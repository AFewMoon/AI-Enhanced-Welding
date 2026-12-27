"""汇总 results/ 下 CSV 与 split_audit.json，生成 DETECTION_BENCHMARK.md。"""
from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path

import common as C


def fmt(v, nd=3):
    try:
        return f"{float(v):.{nd}f}"
    except (TypeError, ValueError):
        return str(v)


def table(rows: list[dict], cols: list[str], headers: dict[str, str] | None = None) -> str:
    headers = headers or {}
    if not rows:
        return "_无数据_"
    head = "| " + " | ".join(headers.get(c, c) for c in cols) + " |"
    sep = "|" + "|".join("---:" for _ in cols) + "|"
    lines = [head, sep]
    for r in rows:
        lines.append("| " + " | ".join(fmt(r.get(c)) for c in cols) + " |")
    return "\n".join(lines)


def load(path: Path) -> list[dict]:
    return C.read_csv(path) if path.exists() else []


def main():
    ap = argparse.ArgumentParser(description="生成对比报告")
    ap.add_argument("--out", type=Path, default=C.RESULTS / "DETECTION_BENCHMARK.md")
    args = ap.parse_args()
    C.ensure_dirs()
    classical = load(C.RESULTS / "classical.csv")
    deep = load(C.RESULTS / "deep.csv")
    speed = load(C.RESULTS / "speed.csv")
    audit = C.read_json(C.PROCESSED / "split_audit.json") if (C.PROCESSED / "split_audit.json").exists() else {}

    lines = ["# 焊缝缺陷检测算法横向对比", ""]
    lines += [f"生成时间：{datetime.now().strftime('%Y-%m-%d %H:%M')}；"
              "评估口径：COCO 101 点插值 AP，单类 Defect（Test），速度为本机单图端到端延迟。", ""]

    # 数据协议
    lines += ["## 1. 数据协议", ""]
    if audit:
        a0 = audit.get("raw", {})
        lines += [f"- 原始：{a0.get('n_images', '?')} 图 / {a0.get('splits', {})}；家族 {a0.get('families', '?')} 个。"]
        for p in C.PROTOCOLS:
            pa = audit.get("protocols", {}).get(p, {})
            sp = pa.get("splits", {})
            desc = "；".join(
                f"{s}: {sp.get(s, {}).get('n_images', '?')} 图 / {sp.get(s, {}).get('n_families', '?')} 族"
                for s in C.SPLITS)
            fo = pa.get("family_overlap", {})
            lines.append(f"- **{p}**：{desc}。跨划分家族重叠：{fo}")
        lines += ["", "> official 存在同族跨划分泄漏（用作泄漏效应度量）；families 为家族干净划分（主结果）。", ""]

    # 主表：families
    lines += ["## 2. 主结果（families 干净划分，Test）", ""]
    sp_ms = {}
    for r in speed:
        name = r["method"].split(":", 1)[1] if ":" in r["method"] else r["method"]
        sp_ms[name] = r["ms_median"]
    rows = []
    for r in classical:
        if r["protocol"] != "families":
            continue
        rows.append({"method": f"C-{r['algo']}", "ap50": r["test_ap50"], "ap": "—",
                     "p": r["test_precision"], "r": r["test_recall"], "f1": r["test_f1"],
                     "dice": r.get("pixel_dice", "—"),
                     "ms": sp_ms.get(r["algo"], r.get("ms_median", "—"))})
    for r in deep:
        if r["protocol"] != "families":
            continue
        rows.append({"method": r["model"], "ap50": r["defect_ap50"], "ap": r["defect_ap50_95"],
                     "p": r["precision"], "r": r["recall"], "f1": r["f1"],
                     "dice": "—", "ms": sp_ms.get(r["model"], r["ms_median"])})
    lines += [table(rows, ["method", "ap50", "ap", "p", "r", "f1", "dice", "ms"],
                    {"ap50": "AP50", "ap": "AP50-95", "p": "P", "r": "R", "ms": "ms/图"}), ""]
    lines += ["> 经典方法 AP 按连通域置信度排序；Dice 为像素级（预测掩膜 vs GT 框栅格化），仅经典方法计算。", ""]

    # 泄漏效应
    lines += ["## 3. 泄漏效应：official → families", ""]
    lk = []
    for r in classical:
        lk.append({"method": f"C-{r['algo']}", "protocol": r["protocol"], "ap50": r["test_ap50"]})
    for r in deep:
        lk.append({"method": r["model"], "protocol": r["protocol"], "ap50": r["defect_ap50"]})
    by = {}
    for r in lk:
        by.setdefault(r["method"], {})[r["protocol"]] = float(r["ap50"])
    delta_rows = []
    for m, d in by.items():
        if "official" in d and "families" in d:
            delta_rows.append({"method": m, "official": d["official"], "families": d["families"],
                               "delta": d["official"] - d["families"]})
    delta_rows.sort(key=lambda x: -abs(x["delta"]))
    lines += [table(delta_rows, ["method", "official", "families", "delta"],
                    {"delta": "ΔAP(off−fam)"}), ""]

    # 速度
    lines += ["## 4. 速度（families/Test，单图端到端）", ""]
    lines += [table(speed, ["method", "device", "ms_median", "fps"],
                    {"ms_median": "ms", "fps": "FPS"}), ""]

    # PR 曲线
    figdir = C.RESULTS / "figures"
    figs = sorted(figdir.glob("pr_*.png")) if figdir.exists() else []
    if figs:
        lines += ["## 5. PR 曲线", ""]
        for f in figs:
            lines += [f"![{f.stem}](figures/{f.name})", ""]

    # 自动结论
    lines += ["## 6. 自动结论", ""]
    if rows:
        best_ap = max(rows, key=lambda r: float(r["ap50"]))
        f1s = [r for r in rows if r.get("f1") not in ("—", None)]
        if f1s:
            best_f1 = max(f1s, key=lambda r: float(r["f1"]))
            lines.append(f"- Test 上 Defect AP50 最高：**{best_ap['method']}**（{best_ap['ap50']}）；F1 最高：**{best_f1['method']}**（{best_f1['f1']}）。")
        else:
            lines.append(f"- Test 上 Defect AP50 最高：**{best_ap['method']}**（{best_ap['ap50']}）。")
    if speed:
        fast = min(speed, key=lambda r: float(r["ms_median"]))
        lines.append(f"- 单图延迟最低：**{fast['method']}**（{fast['ms_median']} ms）。")
    if delta_rows:
        lines.append(f"- 官方划分相对干净划分的平均 AP50 虚高："
                     f"{sum(d['delta'] for d in delta_rows) / len(delta_rows):+.3f}（逐方法见第 3 节）。")
    lines += ["", "## 复现", "",
              "```bash",
              "cd experiments/detbench",
              ".venv 内：pip install -r requirements.txt",
              "python src/prepare_data.py --force",
              "python src/classical.py --protocol both",
              "python src/deep.py --protocol both",
              "python src/bench.py",
              "python src/pr_curves.py",
              "python src/report.py",
              "```"]
    args.out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"写入 {args.out}")


if __name__ == "__main__":
    main()
