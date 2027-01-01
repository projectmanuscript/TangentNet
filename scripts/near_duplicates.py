"""Near-duplicate check between FIVES train and FIVES test."""

import argparse
import json
import os
import sys

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from tangentnet.data import load_record


def phash(rgb):
    g = cv2.resize(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), (32, 32), interpolation=cv2.INTER_AREA).astype(
        np.float32
    )
    d = cv2.dct(g)[:8, :8].ravel()
    return d > np.median(d[1:])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cache", required=True)
    ap.add_argument("--split", required=True)
    ap.add_argument("--max_dist", type=int, default=4)
    ap.add_argument("--out", default=os.path.join(ROOT, "results_eval", "near_duplicates.json"))
    a = ap.parse_args()
    s = json.load(open(a.split))
    tr = s["train"] + s["val"]
    H = {i: phash(load_record(a.cache, i)["rgb"]) for i in tr + s["test"]}
    T = np.stack([H[i] for i in tr])
    pairs = []
    for t in s["test"]:
        d = (T != H[t]).sum(1)
        k = int(d.argmin())
        if d[k] <= a.max_dist:
            pairs.append(dict(test=t, train=tr[k], hamming=int(d[k])))
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(
        dict(count=len(pairs), pairs=pairs, exclude_test_ids=sorted({p["test"] for p in pairs})),
        open(a.out, "w"),
        indent=1,
    )
    print(
        f"{len(pairs)} FIVES test images have a train/val near-duplicate (Hamming <= {a.max_dist}); see {a.out}"
    )


if __name__ == "__main__":
    main()
