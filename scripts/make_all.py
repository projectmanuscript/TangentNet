"""Regenerate every number, table and figure from the saved outputs."""

import argparse
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PY = sys.executable


def run(*args):
    print("+", " ".join(args), flush=True)
    r = subprocess.run([PY, *args], cwd=ROOT)
    if r.returncode:
        sys.exit(f"failed: {' '.join(args)}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cost", action="store_true")
    ap.add_argument("--workers", default="24")
    a = ap.parse_args()
    run("scripts/compare.py", "--out", os.path.join(ROOT, "results_eval", "stats_check"))
    run("scripts/paper.py", "--out", os.path.join(ROOT, "results_eval", "paper"))
    run("scripts/result_images.py")
    for step in ("checks", "coverage", "stats", "sweep", "figures"):
        run("scripts/supplement.py", step, "--workers", a.workers)
    if a.cost:
        run("scripts/supplement.py", "cost")
    print("done")


if __name__ == "__main__":
    main()
