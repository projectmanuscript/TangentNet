"""v2 target accuracy against analytic ground truth on synthetic bench v2."""

from __future__ import annotations

import argparse
import json
import os
import sys
from multiprocessing import Pool

import numpy as np
from scipy import ndimage as ndi

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from tangentnet.synth import make_bench_image
from tangentnet.targets.v2 import angle_diff, compute_targets_v2


def evaluate_image(args):
    seed, cfg, size = args
    d = make_bench_image(seed, size=size, fov_diameter=int(size * 0.94))
    t = compute_targets_v2(d["gt"], d["fov"], cfg)
    ex, rx = d["angles_exact"], d["radius_exact"]
    va, vr = t["angles"], t["radius"]
    m = t["vessel"] > 0
    nexact = np.sum(~np.isnan(ex), -1)
    ends = np.zeros(m.shape, bool)
    if len(d["ends_exact"]):
        e = d["ends_exact"]
        e = e[(e[:, 0] >= 0) & (e[:, 0] < m.shape[0]) & (e[:, 1] >= 0) & (e[:, 1] < m.shape[1])]
        ends[e[:, 0], e[:, 1]] = True
    d_end = ndi.distance_transform_edt(~ends) if ends.any() else np.full(m.shape, np.inf)
    jd = np.zeros(m.shape, bool)
    yy, xx = np.mgrid[0 : m.shape[0], 0 : m.shape[1]]
    for j in d["junctions_exact"]:
        cy, cx = j["centroid"]
        y0, y1 = int(max(cy - 25, 0)), int(min(cy + 26, m.shape[0]))
        x0, x1 = int(max(cx - 25, 0)), int(min(cx + 26, m.shape[1]))
        rj = rx[int(np.clip(round(cy), 0, m.shape[0] - 1)), int(np.clip(round(cx), 0, m.shape[1] - 1))]
        jd[y0:y1, x0:x1] |= np.hypot(yy[y0:y1, x0:x1] - cy, xx[y0:y1, x0:x1] - cx) <= rj + 3
    junc = m & (nexact >= 2) & jd
    near_j = ndi.distance_transform_edt(~junc) <= 3 if junc.any() else np.zeros_like(m)
    near_end = m & (nexact == 1) & (d_end <= 2 * rx + 3)
    interior = m & (nexact == 1) & ~near_end & ~near_j
    out = {}
    for name, s in (("interior", interior), ("end", near_end)):
        err = np.degrees(angle_diff(va[..., 0][s], ex[..., 0][s]))
        err = err[~np.isnan(err)]
        out[name] = dict(err=err.tolist(), rad=np.abs(vr[s] - rx[s]).tolist())
    # junctions: every exact axis vs nearest v2 axis
    ys, xs = np.nonzero(junc)
    errs, rec = [], []
    for y, x in zip(ys, xs):
        vv = va[y, x][~np.isnan(va[y, x])]
        for a in ex[y, x][~np.isnan(ex[y, x])]:
            e = np.degrees(angle_diff(vv, a)).min() if len(vv) else 90.0
            errs.append(e)
            rec.append(e <= 15)
    out["junction"] = dict(err=errs, rad=np.abs(vr[junc] - rx[junc]).tolist(), recall=rec)
    return out


def summarise(results):
    S = {}
    for k in ("interior", "end", "junction"):
        e = np.concatenate([np.asarray(r[k]["err"]) for r in results])
        rd = np.concatenate([np.asarray(r[k]["rad"]) for r in results])
        S[k] = dict(
            n=int(len(e)),
            angle_median=float(np.median(e)) if len(e) else np.nan,
            angle_p90=float(np.percentile(e, 90)) if len(e) else np.nan,
            radius_mae=float(rd.mean()) if len(rd) else np.nan,
        )
    rec = np.concatenate([np.asarray(r["junction"]["recall"]) for r in results])
    S["junction"]["axis_recall_15deg"] = float(rec.mean()) if len(rec) else np.nan
    S["gate1"] = dict(
        junction_angle_ok=S["junction"]["angle_median"] < 8,
        axis_recall_ok=S["junction"]["axis_recall_15deg"] > 0.85,
        interior_radius_ok=S["interior"]["radius_mae"] < 0.5,
    )
    S["gate1"]["pass"] = all(S["gate1"].values())
    return S


def run(seeds, cfg, size, workers):
    with Pool(workers) as p:
        return summarise(p.map(evaluate_image, [(s, cfg, size) for s in seeds]))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--seed0", type=int, default=6000)
    ap.add_argument("--size", type=int, default=1024)
    ap.add_argument("--sweep", action="store_true")
    ap.add_argument(
        "--workers",
        type=int,
        default=int(os.environ.get("TANGENTNET_WORKERS", max(1, min(6, (os.cpu_count() or 2) - 1)))),
    )
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    seeds = list(range(a.seed0, a.seed0 + a.n))
    res = {}
    if a.sweep:
        for s in (2.0, 3.0, 4.0):
            for jm in (1.0, 2.0, 3.0):
                r = run(seeds, dict(arc_sigma=s, junction_margin=jm), a.size, a.workers)
                res[f"sigma{s:g}_margin{jm:g}"] = r
                print(
                    f"sigma={s:g} margin={jm:g}: junction {r['junction']['angle_median']:.1f} deg, "
                    f"recall {r['junction']['axis_recall_15deg']:.2f}, interior MAE {r['interior']['radius_mae']:.2f}"
                )
    else:
        res = run(seeds, {}, a.size, a.workers)
        for k in ("interior", "end", "junction"):
            r = res[k]
            print(
                f"{k:9s} n={r['n']:7d}  angle {r['angle_median']:.1f} ({r['angle_p90']:.1f}) deg  radius MAE {r['radius_mae']:.2f} px"
            )
        print(f"junction axis recall (15 deg): {res['junction']['axis_recall_15deg']:.2f}")
        print("Gate 1:", "PASS" if res["gate1"]["pass"] else "FAIL", res["gate1"])
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1, default=float)


if __name__ == "__main__":
    main()
