"""leakbench 一键入口：跑各数据集审计 → 汇总 cross_audit.json + leak cards。"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import adapters  # noqa: E402
import maw  # noqa: E402

RESULTS = HERE.parent / "results"


def _dump(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


def run_hf() -> dict:
    out = adapters.audit_hf_od()
    _dump(RESULTS / "hf-od" / "audit.json", out)
    return out


def run_weld_surface() -> dict:
    out = adapters.audit_weld_surface()
    _dump(RESULTS / "weld-surface" / "audit.json", out)
    return out


def run_riawelc() -> dict:
    out = adapters.audit_riawelc()
    _dump(RESULTS / "riawelc" / "audit.json", out)
    return out


def summarize_image(out: dict) -> dict:
    s = {
        "dataset": out["dataset"],
        "modality": "image",
        "n_items": out["n_items"],
        "counts": out["counts"],
        "groups_total": {k: v["n_groups_total"] for k, v in out["groups"].items()},
        "group_leak": out["groups"],
        "exact": out["exact_duplicates"],
        "near8": out["near_duplicates"]["thresholds"]["8"] if out.get("near_duplicates") else None,
        "nearest_ref": out["near_duplicates"].get("reference_nearest") if out.get("near_duplicates") else None,
        "recommended_groups": out["near_duplicates"].get("recommended_groups") if out.get("near_duplicates") else None,
    }
    return s


def summarize_maw(a: dict) -> dict:
    off = a["protocols"]["A_official_run_split"]
    b0 = a["protocols"]["B_random_cycle_split_seed0"]
    bs = a["protocols"]["B_random_cycle_split_10seeds"]
    return {
        "dataset": a["dataset"],
        "modality": "tabular/time-series",
        "n_items": a["n_cycles"],
        "n_labeled_cycles": a["n_labeled_cycles"],
        "n_runs": a["n_runs"],
        "n_experiments": a["n_experiments"],
        "official": {
            "splits": off["splits"],
            "leak_to_train": off["leak_to_train"],
            "run_overlap": off["run_overlap"],
            "experiment_overlap": off["experiment_overlap"],
        },
        "random_cycle_seed0": {
            "leak_to_train": b0["leak_to_train"],
            "run_overlap": b0["run_overlap"],
        },
        "random_cycle_10seeds": bs,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="*", default=["hf-od", "weld-surface", "maw", "riawelc"],
                    choices=["hf-od", "weld-surface", "maw", "riawelc"])
    args = ap.parse_args()
    RESULTS.mkdir(parents=True, exist_ok=True)
    cross = {}
    cpath = RESULTS / "cross_audit.json"
    if cpath.exists():
        try:
            cross = json.loads(cpath.read_text(encoding="utf-8"))
        except Exception:
            cross = {}
    if "hf-od" in args.datasets:
        cross["hf-od"] = summarize_image(run_hf())
    if "weld-surface" in args.datasets:
        cross["weld-surface"] = summarize_image(run_weld_surface())
    if "riawelc" in args.datasets:
        cross["riawelc"] = summarize_image(run_riawelc())
    if "maw" in args.datasets:
        maw.main()
        a = json.loads((RESULTS / "maw" / "audit.json").read_text(encoding="utf-8"))
        cross["maw"] = summarize_maw(a)
    _dump(cpath, cross)
    print("wrote", RESULTS / "cross_audit.json")


if __name__ == "__main__":
    main()