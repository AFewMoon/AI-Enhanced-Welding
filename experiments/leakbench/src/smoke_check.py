"""E7 冒烟自检：不重训、不重算特征，只校验全部主结果文件存在且关键字段齐全，
并用缓存 JSON 重出两张主图（fig10 泄漏矩阵、fig9 剂量-反应）。

用法（项目根）：.venv\\Scripts\\python.exe experiments\\leakbench\\src\\smoke_check.py
退出码 0 = 全 PASS；1 = 有 FAIL（缺文件/缺字段）。
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
LEAK = ROOT / "experiments" / "leakbench" / "results"
DET = ROOT / "experiments" / "detbench" / "results"
ARC = ROOT / "experiments" / "arcweld" / "results"
CLS = ROOT / "experiments" / "clsbench" / "results"

checks: list[tuple[str, bool, str]] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    checks.append((name, bool(ok), detail))


def load(p: Path):
    return json.loads(p.read_text(encoding="utf-8"))


def main() -> int:
    # ---- E1 ----
    for ds in ("hf-od", "weld-surface", "maw", "riawelc"):
        p = LEAK / ds / "audit.json"
        check(f"leakbench/{ds}/audit.json", p.exists())
    if (LEAK / "cross_audit.json").exists():
        c = load(LEAK / "cross_audit.json")
        check("cross_audit 4 datasets", all(k in c for k in ("hf-od", "weld-surface", "maw", "riawelc")), str(list(c)))
    p = LEAK / "riawelc" / "audit.json"
    if p.exists():
        a = load(p)
        test_share = a["exact_duplicates"]["per_split"]["test"].get("share_matching_ref", 0)
        check("RIAWELC test exact=100%", abs(test_share - 1.0) < 1e-9, f"share={test_share}")
        exp = a["groups"]["radiograph"]["splits"]["test"]["item_leak_rate"]
        check("RIAWELC radiograph test leak=100%", abs(exp - 1.0) < 1e-9, f"rate={exp}")
    p = LEAK / "hf-od" / "audit.json"
    if p.exists():
        a = load(p)
        tc = a["groups"]["family_coarse"]["splits"]["valid"]
        check("HF-OD regression e1 valid group=60.4%", abs(tc["group_leak_rate"] - 0.604) < 0.002, str(tc))
    for ds in ("hf-od", "weld-surface", "maw", "riawelc"):
        check(f"data card {ds}.md", (ROOT / "docs" / "datacards" / f"{ds}.md").exists())
    # ---- E2 ----
    for f in ("annotation_validity.json", "annotation_validity_breakdown.json", "E2_SUMMARY.md"):
        check(f"E2 {f}", (LEAK / f).exists())
    # ---- E3 (optional until finished) ----
    deep_csv = DET / "deep.csv"
    if deep_csv.exists():
        n = sum(1 for _ in deep_csv.open(encoding="utf-8")) - 1
        check("detbench/deep.csv >= 31 rows", n >= 31, f"rows={n}")
    else:
        check("detbench/deep.csv", False)
    # ---- E4 ----
    p = CLS / "probe.json"
    if p.exists():
        pr = load(p)
        check("probe.json official test acc", "accuracy" in pr["protocols"]["official"]["test"],
              str(pr["protocols"]["official"]["test"].get("accuracy")))
        check("probe.json radiograph 3 seeds", pr["protocols"]["radiograph_grouped5"]["summary"]["n_seeds"] == 3,
              str(pr["protocols"]["radiograph_grouped5"]["summary"]["n_seeds"]))
        check("probe.json plate 3 seeds", pr["protocols"]["plate_grouped5"]["summary"]["n_seeds"] == 3,
              str(pr["protocols"]["plate_grouped5"]["summary"]["n_seeds"]))
    else:
        check("probe.json", False)
    check("clsbench/E4_SUMMARY.md", (CLS / "E4_SUMMARY.md").exists())
    # ---- E5 ----
    p = ARC / "protocol_matrix.json"
    if p.exists():
        pm = load(p)
        need = {"A_official", "run_cv5", "repeated_run5"}
        ok = all(need <= set(v) for v in pm["matrix"].values())
        check("protocol_matrix 6 models × 3 protocols", len(pm["matrix"]) == 6 and ok, str(
            {k: sorted(v) for k, v in pm["matrix"].items()}))
        check("protocol_matrix rank flips present", "A_vs_repeated_run5" in pm.get("rank_flips", {}))
    else:
        check("protocol_matrix.json", False)
    check("arcweld/fig8_protocol_forest.png", (ARC / "fig8_protocol_forest.png").exists())
    # ---- E6 figure regeneration (reads cache only, seconds) ----
    for script in ("make_fig_matrix.py", "make_dose_response.py"):
        r = subprocess.run([sys.executable, str(HERE / script)], cwd=str(HERE), capture_output=True, text=True)
        check(f"regen {script}", r.returncode == 0, (r.stderr or r.stdout).strip()[-200:])
    check("fig10_leakage_matrix.png", (LEAK / "fig10_leakage_matrix.png").exists())
    check("dose_response.json", (LEAK / "dose_response.json").exists())
    check("fig9_dose_response.png", (LEAK / "fig9_dose_response.png").exists())
    # ---- E7 ----
    check("requirements-lock.txt", (ROOT / "requirements-lock.txt").exists())
    check("docs/reproducibility.md", (ROOT / "docs" / "reproducibility.md").exists())
    for f in ("ml_reproducibility_checklist.md", "broader_impact.md", "coi.md", "release_checklist.md"):
        check(f"docs/submission/{f}", (ROOT / "docs" / "submission" / f).exists())

    print(f"\n== smoke_check: {sum(1 for _, ok, _ in checks if ok)}/{len(checks)} PASS ==")
    for name, ok, detail in checks:
        if not ok:
            print(f"  [FAIL] {name}  {detail}")
    if all(ok for _, ok, _ in checks):
        print("  ALL PASS")
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())