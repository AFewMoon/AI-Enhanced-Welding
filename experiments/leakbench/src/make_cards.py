"""从 audit.json 生成每个数据集的 leak_card.md（数据卡里的“泄漏体检”一节）。"""
from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
RES = HERE.parent / "results"
CARDS = RES / "leak_cards"


def card_image(a: dict) -> str:
    lines = [f"# Leak card — {a['dataset']}", ""]
    meta = a.get("meta", {})
    for k in ("title", "source", "license", "official_splits"):
        if meta.get(k):
            lines.append(f"- **{k}**: {meta[k]}")
    lines += ["", "## Splits", "", "| split | items |", "|---|---:|"]
    for s, n in a["counts"].items():
        lines.append(f"| {s} | {n} |")
    lines += ["", "## 分组泄漏（ref = train）", "",
              "| 分组口径 | 总组数 | 划分 | 组数 | 命中 train 组 | 组泄漏率 | 图像泄漏率 |",
              "|---|---:|---|---:|---:|---:|---:|"]
    for v, g in a["groups"].items():
        for s, d in g["splits"].items():
            lines.append(f"| {v} | {g['n_groups_total']} | {s} | {d['groups']} | {d['groups_in_ref']} | "
                         f"{d['group_leak_rate']*100:.1f}% | {d['item_leak_rate']*100:.1f}% |")
    ex = a["exact_duplicates"]
    lines += ["", "## 精确重复（sha256）", "",
              f"- 重复组 {ex['n_exact_dup_groups']} 个（{ex['n_exact_dup_items']} 张），其中跨划分 {ex['n_cross_split_groups']} 组"]
    for s, d in ex["per_split"].items():
        extra = f"，与 train 字节相同 {d['share_matching_ref']*100:.2f}%" if "share_matching_ref" in d else ""
        lines.append(f"- {s}: 有跨划分重复 {d['items_with_cross_split_dup']}/{d['items']}（{d['share']*100:.2f}%）{extra}")
    nd = a.get("near_duplicates")
    if nd:
        lines += ["", "## 近重复（dHash，不同阈值）", "",
                  "| 阈值 T | 跨划分连通分量 | 跨划分连通图像 | valid 中与 train 连通 | test 中与 train 连通 | 最大连通组 |",
                  "|---:|---:|---:|---:|---:|---:|"]
        for t, d in nd["thresholds"].items():
            ps = d["per_split"]
            v_l = f"{ps['valid']['share_linked_to_ref']*100:.1f}%" if "valid" in ps and "share_linked_to_ref" in ps["valid"] else "—"
            t_l = f"{ps['test']['share_linked_to_ref']*100:.1f}%" if "test" in ps and "share_linked_to_ref" in ps["test"] else "—"
            lines.append(f"| {t} | {d['n_cross_split_components']} | {d['n_cross_split_items']} | {v_l} | {t_l} | {d['largest_component']} |")
        nr = nd.get("reference_nearest")
        if nr:
            lines += ["", "最近邻（到 train 的最小汉明距离 ≤ T）占比（与 weldbench e1 同口径）：", ""]
            for s, d in nr.items():
                lines.append(f"- {s}: " + "，".join(f"≤{k}: {v*100:.1f}%" for k, v in d["shares"].items()))
        rg = nd.get("recommended_groups")
        if rg:
            lines += ["", f"推荐分组规则 `{rg['rule']}`：{rg['n_groups']} 组，最大组 {rg['largest_group']} 张，"
                          f"单张组 {rg['n_singleton_groups']} 个，跨官方划分的组 {rg['n_groups_spanning_official_splits']} 个"]
    return "\n".join(lines) + "\n"


def card_maw(a: dict) -> str:
    off = a["protocols"]["A_official_run_split"]
    b0 = a["protocols"]["B_random_cycle_split_seed0"]
    bs = a["protocols"]["B_random_cycle_split_10seeds"]
    lines = [f"# Leak card — {a['dataset']}", "",
             f"- cycles: {a['n_cycles']:,}（labeled {a['n_labeled_cycles']:,}）",
             f"- runs: {a['n_runs']}，experiments: {a['n_experiments']}",
             f"- labels: {a['label_counts']}", "",
             "## 协议 A：官方 run 级划分", "",
             "| split | cycles | runs | experiments | item leak（run 复现于 train） |", "|---|---:|---:|---|---:|"]
    for s in ("train", "valid", "test"):
        d = off["splits"][s]
        if s == "train":
            lines.append(f"| train | {d['cycles']:,} | {d['runs']} | {d['experiments']} | — |")
        else:
            lk = off["leak_to_train"][s]
            lines.append(f"| {s} | {d['cycles']:,} | {d['runs']} | {d['experiments']} | "
                         f"{lk['item_leak_rate']*100:.1f}%（{lk['items_in_ref_runs']}/{lk['eval_items']}） |")
    lines += ["", f"run 重叠：{off['run_overlap']}；experiment 在各划分：{off['experiment_overlap']}", "",
              "## 协议 B：随机 cycle 划分（seed 0）", "",
              "| split | cycles | runs | item leak（run 复现于 train） |", "|---|---:|---:|---:|"]
    for s in ("train", "valid", "test"):
        d = b0["splits"][s]
        if s == "train":
            lines.append(f"| train | {d['cycles']:,} | {d['runs']} | — |")
        else:
            lk = b0["leak_to_train"][s]
            lines.append(f"| {s} | {d['cycles']:,} | {d['runs']} | {lk['item_leak_rate']*100:.1f}% |")
    lines += ["", f"seed0 run 重叠：{b0['run_overlap']}",
              f"10 个 seed 平均：test item leak {bs['test_item_leak_rate_mean']*100:.1f}%"
              f"（range {bs['test_item_leak_rate_range']}），test run leak {bs['test_run_leak_rate_mean']*100:.1f}%"]
    return "\n".join(lines) + "\n"


def main():
    CARDS.mkdir(parents=True, exist_ok=True)
    for name in ("hf-od", "weld-surface", "riawelc"):
        p = RES / name / "audit.json"
        if p.exists():
            a = json.loads(p.read_text(encoding="utf-8"))
            (CARDS / f"{name}.md").write_text(card_image(a), encoding="utf-8")
            print("wrote", CARDS / f"{name}.md")
    p = RES / "maw" / "audit.json"
    if p.exists():
        a = json.loads(p.read_text(encoding="utf-8"))
        (CARDS / "maw.md").write_text(card_maw(a), encoding="utf-8")
        print("wrote", CARDS / "maw.md")


if __name__ == "__main__":
    main()