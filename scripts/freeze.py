"""Check every finished run and write frozen_runs.json (checkpoint, threshold, config)."""

import argparse
import glob
import hashlib
import json
import math
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def file_hash(paths):
    h = hashlib.sha256()
    for p in sorted(paths):
        h.update(open(p, "rb").read())
    return h.hexdigest()[:16]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs", default=os.path.join(ROOT, "runs"))
    ap.add_argument("--out", default=os.path.join(ROOT, "frozen_runs.json"))
    ap.add_argument(
        "--pattern",
        default="*_s*",
        help="run folders to freeze, comma-separated globs (B2 alone: b2_s*, DECISIONS 21; extra seeds: DECISIONS 25)",
    )
    a = ap.parse_args()
    dec = (
        json.load(open(os.path.join(ROOT, "configs", "decisions.json")))
        if os.path.exists(os.path.join(ROOT, "configs", "decisions.json"))
        else {}
    )
    runs, problems = [], []
    dirs = sorted({d for pat in a.pattern.split(",") for d in glob.glob(os.path.join(a.runs, pat.strip()))})
    for d in dirs:
        name = os.path.basename(d)
        need = ["done.json", "best.pt", "threshold.json", "val_summary.json", "config.json"]
        miss = [f for f in need if not os.path.exists(os.path.join(d, f))]
        if os.path.exists(os.path.join(d, "failed.json")):
            problems.append(f"{name}: failed ({json.load(open(os.path.join(d, 'failed.json')))})")
            continue
        if miss:
            problems.append(f"{name}: missing {miss}")
            continue
        s = json.load(open(os.path.join(d, "val_summary.json")))
        if any(isinstance(v, float) and math.isnan(v) for v in s["val_at_threshold"].values()):
            problems.append(f"{name}: NaN in validation summary")
            continue
        runs.append(
            dict(
                run=name,
                checkpoint=os.path.join(d, "best.pt"),
                checkpoint_sha=file_hash([os.path.join(d, "best.pt")]),
                threshold=json.load(open(os.path.join(d, "threshold.json")))["threshold"],
                config=json.load(open(os.path.join(d, "config.json"))),
                best=s["best"],
            )
        )
    if problems:
        print("Not frozen. Find the cause before rerunning:\n  " + "\n  ".join(problems))
        raise SystemExit(1)
    eval_code = glob.glob(os.path.join(ROOT, "tangentnet", "**", "*.py"), recursive=True) + glob.glob(
        os.path.join(ROOT, "scripts", "evaluate.py")
    )
    out = dict(
        runs=runs,
        inference_mode=dec.get("infer_mode", {}).get("mode", "whole"),
        decisions=dec,
        eval_code_sha=file_hash(eval_code),
    )
    json.dump(out, open(a.out, "w"), indent=1, default=str)
    print(f"froze {len(runs)} runs -> {a.out}. Now: git add -A && git commit -m freeze && git tag final-v1")


if __name__ == "__main__":
    main()
