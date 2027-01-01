"""Resultant images for every evaluated image (after the test pass."""

import argparse
import os
import sys
from multiprocessing import Pool

import numpy as np
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from paper import thr_of
from tangentnet.data import load_record

MODELS = ["b1", "b2", "b3", "b8", "a5"]
COHORTS = ["fives_test", "synthetic_test", "stress", "stress_clean", "stare", "chase_db1", "hrf", "idrid"]
CACHE_OF = dict(
    fives_test="fives",
    synthetic_test="synthetic",
    stress="stress",
    stress_clean="stress_clean",
    stare="stare",
    chase_db1="chase_db1",
    hrf="hrf",
    idrid="idrid",
)
PAL = [255, 255, 255, 64, 64, 64, 227, 192, 0, 0, 114, 178, 215, 215, 215] + [0] * (256 * 3 - 15)


def one(job):
    cohort, model, rid, out = job
    run = f"{model}_s0"
    pf = os.path.join(ROOT, "runs", run, "pred", cohort, f"{rid}.npz")
    if not os.path.exists(pf):
        return 0
    rec = load_record(os.path.join(ROOT, "cache", CACHE_OF[cohort]), rid)
    fov = rec["fov"] > 0
    pred = (np.load(pf)["prob"].astype(np.float32) >= np.float32(thr_of(run))) & fov
    img = np.zeros(pred.shape, np.uint8)
    gt = rec.get("gt")
    if gt is not None and cohort != "idrid":
        g = (gt > 0) & fov
        img[pred & g], img[~pred & g], img[pred & ~g] = 1, 2, 3
    else:
        img[pred] = 1
    img[~fov] = 4
    d = os.path.join(out, cohort, model)
    os.makedirs(d, exist_ok=True)
    im = Image.fromarray(img, "P")
    im.putpalette(PAL)
    im.save(os.path.join(d, f"{rid}.png"), optimize=True, bits=4)
    return 1


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=os.path.join(ROOT, "results_eval", "images"))
    ap.add_argument("--workers", type=int, default=12)
    a = ap.parse_args()
    jobs = []
    for c in COHORTS:
        ids = sorted(
            os.path.basename(f)[:-4] for f in os.listdir(os.path.join(ROOT, "runs", "a5_s0", "pred", c))
        )
        jobs += [(c, m, rid, a.out) for m in MODELS for rid in ids]
    with Pool(a.workers) as p:
        n = sum(p.imap_unordered(one, jobs, chunksize=8))
    print(f"{n} images written to {a.out}")


if __name__ == "__main__":
    main()
