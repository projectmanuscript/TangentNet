"""Clinical agreement."""

import argparse
import glob
import json
import os
import re
import sys
from multiprocessing import Pool

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from tangentnet.data import load_record
from tangentnet.eval.biomarkers import tortuosity_and_branches, vessel_density
from tangentnet.stats import icc_2_1


def measure(mask, fov):
    _, nb = tortuosity_and_branches(mask & fov)
    return vessel_density(mask, fov), nb


def gt_one(args):
    cache, rid = args
    rec = load_record(cache, rid)
    fov = rec["fov"] > 0
    d, b = measure((rec["gt"] > 0) & fov, fov)
    return rid, d, b


def pred_one(args):
    cache, rid, f, thr = args
    fov = load_record(cache, rid)["fov"] > 0
    d, b = measure((np.load(f)["prob"].astype(np.float32) >= thr) & fov, fov)
    return rid, d, b


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", default=os.path.join(ROOT, "runs"))
    ap.add_argument("--models", default="b1,b3,a5")
    ap.add_argument("--name", default="fives_test")
    ap.add_argument("--cache", default=os.path.join(ROOT, "cache", "fives"))
    ap.add_argument("--out", default=os.path.join(ROOT, "results_eval", "clinical"))
    ap.add_argument(
        "--workers",
        type=int,
        default=int(os.environ.get("TANGENTNET_WORKERS", max(1, min(6, (os.cpu_count() or 2) - 1)))),
    )
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    runs = []
    for m in a.models.split(","):
        for d in sorted(glob.glob(os.path.join(a.runs, f"{m}_s*"))):
            if re.match(rf"{re.escape(m)}_s\d+$", os.path.basename(d)) and os.path.isdir(
                os.path.join(d, "pred", a.name)
            ):
                runs.append((m, int(d.rsplit("_s", 1)[1]), d))
    if not runs:
        sys.exit(f"no predictions under {a.runs}/<model>_s<k>/pred/{a.name}; run the test pass first")
    ids = sorted(
        os.path.basename(f)[:-4] for f in glob.glob(os.path.join(runs[0][2], "pred", a.name, "*.npz"))
    )
    with Pool(a.workers) as p:
        gt = {rid: (d, b) for rid, d, b in p.imap_unordered(gt_one, [(a.cache, r) for r in ids])}
    rows = []
    for m, s, d in runs:
        thr = json.load(open(os.path.join(d, "threshold.json")))["threshold"]
        jobs = [(a.cache, r, os.path.join(d, "pred", a.name, f"{r}.npz"), thr) for r in ids]
        with Pool(a.workers) as p:
            for rid, dens, br in p.imap_unordered(pred_one, jobs):
                rows.append(
                    dict(
                        model=m,
                        seed=s,
                        id=rid,
                        density_pred=dens,
                        density_gt=gt[rid][0],
                        branches_pred=br,
                        branches_gt=gt[rid][1],
                    )
                )
    df = pd.DataFrame(rows).sort_values(["model", "seed", "id"])
    df.to_csv(os.path.join(a.out, "per_image.csv"), index=False)
    per_seed = []
    for (m, s), g in df.groupby(["model", "seed"]):
        per_seed.append(
            dict(
                model=m,
                seed=s,
                density_MAE=float(np.mean(np.abs(g.density_pred - g.density_gt))),
                density_ICC=icc_2_1(g.density_pred, g.density_gt),
                branches_MAE=float(np.mean(np.abs(g.branches_pred - g.branches_gt))),
                branches_ICC=icc_2_1(g.branches_pred, g.branches_gt),
            )
        )
    ps = pd.DataFrame(per_seed)
    ps.to_csv(os.path.join(a.out, "per_seed.csv"), index=False)
    agg = ps.groupby("model").agg(["mean", "std", "count"]).drop(columns="seed", level=0)
    agg.columns = ["_".join(c) for c in agg.columns]
    agg.to_csv(os.path.join(a.out, "summary.csv"))
    print(agg.round(4).to_string())


if __name__ == "__main__":
    main()
