"""One-shot pipeline: download+verify -> audit -> baselines -> figures."""

import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
PY = os.path.join(ROOT, ".venv", "Scripts", "python.exe")
ENV = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
           OPENBLAS_NUM_THREADS="1")


def run(script, *args):
    print(f"\n=== {script} {' '.join(args)} ===", flush=True)
    rc = subprocess.call([PY, os.path.join(HERE, script), *args], cwd=ROOT,
                         env=ENV)
    if rc != 0:
        sys.exit(f"{script} failed with exit code {rc}")
    return rc


if __name__ == "__main__":
    run("fetch.py")
    run("audit.py")
    run("baseline.py")
    run("figures.py")
