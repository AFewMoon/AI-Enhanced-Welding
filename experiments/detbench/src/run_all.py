"""一键编排：数据准备 → 经典基线 → 深度基线 → 速度 → 报告。

用法（在 experiments/detbench 下，使用 venv python）：
    python src/run_all.py --steps data,classical,deep,speed,report
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parent
STEPS = {
    "data": ["prepare_data.py", "--force"],
    "classical": ["classical.py", "--protocol", "both"],
    "deep": ["deep.py", "--protocol", "both",
             "--models", "yolo11n", "yolov8n", "yolo11s", "yolov8s", "--epochs", "30"],
    "speed": ["bench.py"],
    "pr": ["pr_curves.py"],
    "report": ["report.py"],
}


def main():
    ap = argparse.ArgumentParser(description="detbench 一键流水线")
    ap.add_argument("--steps", default="data,classical,deep,speed,pr,report")
    args = ap.parse_args()
    steps = [s.strip() for s in args.steps.split(",") if s.strip()]
    for s in steps:
        if s not in STEPS:
            raise SystemExit(f"未知步骤：{s}（可选 {list(STEPS)}）")
        cmd = [sys.executable] + [str(SRC / STEPS[s][0])] + STEPS[s][1:]
        print("$", " ".join(cmd), flush=True)
        subprocess.run(cmd, cwd=SRC, check=True)


if __name__ == "__main__":
    main()
