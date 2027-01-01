"""Camera scale per cohort."""

import argparse
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from tangentnet.data import load_index, load_record
from tangentnet.targets.graph import build_graph


def branch_radii(mask):
    G = build_graph(mask)
    return np.array(
        [
            float(np.median(np.maximum(G.dt[b.coords[:, 0], b.coords[:, 1]] - 0.25, 0.5)))
            for b in G.branches
            if len(b.coords) >= 3
        ]
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--caches", nargs="+", required=True)
    ap.add_argument("--out", default=os.path.join(ROOT, "results_eval", "camera_scale.csv"))
    a = ap.parse_args()
    rows = []
    for c in a.caches:
        rs = []
        for r in load_index(c):
            if not r.get("has_gt"):
                continue
            rec = load_record(c, r["id"])
            rs.append(branch_radii(rec["vessel"]))
        if not rs:
            continue
        rs = np.concatenate(rs)
        top = np.sort(rs)[-max(1, int(0.05 * len(rs))) :]
        rows.append(
            dict(
                cohort=os.path.basename(os.path.normpath(c)),
                branches=len(rs),
                radius_median=np.median(rs),
                radius_p90=np.percentile(rs, 90),
                thickest5pct_median=np.median(top),
            )
        )
    df = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    df.to_csv(a.out, index=False)
    print(df.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
