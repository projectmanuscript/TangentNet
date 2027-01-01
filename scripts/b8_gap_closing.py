"""B8 = B1 + orientation-aware gap closing, applied to each of B1's three seeds."""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys

import numpy as np
from scipy import ndimage as ndi

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from tangentnet.targets.v2 import render_bins
from tangentnet.vessels import K, hessian_field, support_map

SETTINGS = dict(support=0.25, steps=2, low_factor=0.5, sigmas="1,1.5,2,3,4 (tangentnet.vessels.SIGMAS)")
COHORTS = {
    "fives_test": ("fives", {}),
    "synthetic_test": ("synthetic", {}),
    "stress": ("stress", {}),
    "stress_clean": ("stress_clean", {"zone": "stress"}),
    "stare": ("stare", {}),
    "chase_db1": ("chase_db1", {}),
    "hrf": ("hrf", {}),
    "drive_test": ("drive", {}),
    "rite": ("rite", {}),
    "idrid": ("idrid", {"lesion": True}),
}


def close_gaps(prob, thr, fov):
    mask = (prob >= thr) & fov
    ok = fov.astype(np.float32)
    v, ang, sig = hessian_field(255.0 * (1.0 - prob.astype(np.float32)), fov.astype(np.float32))
    o = render_bins((ang % np.pi)[..., None], K)
    r = np.sqrt(2.0) * sig
    allowed = (prob >= SETTINGS["low_factor"] * thr) & fov
    out = mask.copy()
    for _ in range(SETTINGS["steps"]):
        C = support_map(out.astype(np.float32) * ok, o, r)
        grow = (C > SETTINGS["support"]) & allowed
        out = ndi.binary_propagation(out, mask=out | grow, structure=np.ones((3, 3)))
    p2 = prob.astype(np.float32).copy()
    p2[out & ~mask] = max(thr, 1e-3)
    return p2, int((out & ~mask).sum())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True, help="a finished B1 run with its test-pass predictions")
    ap.add_argument("--out", required=True)
    ap.add_argument(
        "--workers",
        type=int,
        default=int(os.environ.get("TANGENTNET_WORKERS", max(1, min(6, (os.cpu_count() or 2) - 1)))),
    )
    a = ap.parse_args()
    from scripts_evaluate import score

    thr = json.load(open(os.path.join(a.run, "threshold.json")))["threshold"]
    os.makedirs(a.out, exist_ok=True)
    json.dump(
        dict(base_run=os.path.abspath(a.run), threshold=thr, **SETTINGS),
        open(os.path.join(a.out, "config.json"), "w"),
        indent=1,
    )
    json.dump(
        dict(threshold=thr, infer="from B1"), open(os.path.join(a.out, "threshold.json"), "w"), indent=1
    )
    for name, (cache, opt) in COHORTS.items():
        src = os.path.join(a.run, "pred", name)
        if not os.path.isdir(src) or os.path.exists(os.path.join(a.out, "eval", f"{name}.csv")):
            continue
        cpath = os.path.join(ROOT, "cache", cache)
        dst = os.path.join(a.out, "pred", name)
        os.makedirs(dst, exist_ok=True)
        ids, grown = [], 0
        for f in sorted(glob.glob(os.path.join(src, "*.npz"))):
            rid = os.path.basename(f)[:-4]
            ids.append(rid)
            g = os.path.join(dst, f"{rid}.npz")
            if os.path.exists(g):
                continue
            prob = np.load(f)["prob"].astype(np.float32)
            from tangentnet.data import load_record

            fov = load_record(cpath, rid)["fov"] > 0
            p2, n = close_gaps(prob, thr, fov)
            grown += n
            np.savez_compressed(g, prob=p2.astype(np.float16))
        print(f"{name}: {len(ids)} images, {grown} pixels added by gap closing")
        zone = os.path.join(ROOT, "cache", opt["zone"]) if opt.get("zone") else None
        score(
            cpath,
            ids,
            dst,
            thr,
            os.path.join(a.out, "eval", f"{name}.csv"),
            a.workers,
            lesion_cohort=bool(opt.get("lesion")),
            zone_cache=zone,
        )
    json.dump(dict(status="done"), open(os.path.join(a.out, "done.json"), "w"))


if __name__ == "__main__":
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "scripts_evaluate", os.path.join(ROOT, "scripts", "evaluate.py")
    )
    mod = importlib.util.module_from_spec(spec)
    sys.modules["scripts_evaluate"] = mod
    spec.loader.exec_module(mod)
    main()
