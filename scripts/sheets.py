"""Review sheets."""

import argparse
import json
import os
import sys

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from tangentnet.data import load_index, load_record


def target_sheet(rec):
    rgb = rec["rgb"][..., ::-1].copy()
    v = rec["vessel"] > 0
    a = rec["angles"][..., 0].astype(np.float32)
    hsv = np.zeros(rgb.shape, np.uint8)
    hsv[..., 0] = np.where(v, np.nan_to_num(a) / np.pi * 179, 0).astype(np.uint8)
    hsv[..., 1] = 255
    hsv[..., 2] = v * 255
    ori = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
    r = rec["radius"].astype(np.float32) * v
    rad = (
        cv2.applyColorMap(np.clip(r / 8 * 255, 0, 255).astype(np.uint8), cv2.COLORMAP_VIRIDIS) * v[..., None]
    )
    for j in rec.get("junctions", []):
        y, x = (int(round(c)) for c in j["centroid"])
        if j["kind"] == "crossing":
            cv2.drawMarker(ori, (x, y), (0, 0, 255), cv2.MARKER_TILTED_CROSS, 14, 2)
        elif j["kind"] == "bifurcation":
            cv2.circle(ori, (x, y), 6, (0, 255, 255), 2)
    for y, x in rec.get("endpoints", np.zeros((0, 2), int)):
        cv2.circle(ori, (int(x), int(y)), 3, (255, 255, 0), -1)
    txt = f"radius px: median {np.median(r[v]):.2f}, p1 {np.percentile(r[v], 1):.2f}, p99 {np.percentile(r[v], 99):.2f}"
    cv2.putText(rad, txt, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
    return np.concatenate([rgb, ori, rad], 1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=["targets", "stress", "rite"])
    ap.add_argument("--cache", required=True)
    ap.add_argument("--split")
    ap.add_argument("--out", default=os.path.join(ROOT, "sheets"))
    ap.add_argument("--n", type=int, default=2)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    index = load_index(a.cache)
    if a.what == "targets":
        allowed = None
        if a.split:
            s = json.load(open(a.split))
            allowed = set(s["train"] + s["val"])  # never look at test masks
        rng = np.random.default_rng(0)
        for cls in sorted({r["cls"] for r in index}):
            ids = [r["id"] for r in index if r["cls"] == cls and (allowed is None or r["id"] in allowed)]
            for rid in rng.choice(ids, min(a.n, len(ids)), replace=False):
                cv2.imwrite(
                    os.path.join(a.out, f"target_{cls}_{rid}.jpg"), target_sheet(load_record(a.cache, rid))
                )
    elif a.what == "stress":
        les = json.load(open(os.path.join(a.cache, "lesions.json")))["lesions"]
        for rid in [r["id"] for r in index][: a.n]:
            rec = load_record(a.cache, rid)
            img = rec["rgb"][..., ::-1].copy()
            for L in les[rid]:
                col = (0, 255, 0) if L["placement"] == "on" else (255, 0, 255)
                cv2.circle(img, (L["centre"][1], L["centre"][0]), int(L["eq_radius"]) + 6, col, 1)
            cv2.imwrite(
                os.path.join(a.out, f"stress_{rid}.png"), np.concatenate([rec["rgb"][..., ::-1], img], 1)
            )
    else:
        for r in index[: a.n]:
            rec = load_record(a.cache, r["id"])
            img = rec["av"][..., ::-1].copy() if "av" in rec else rec["rgb"][..., ::-1].copy()
            for j in rec.get("junctions_gt", []):
                y, x = (int(round(c)) for c in j["centroid"])
                if j["kind"] == "crossing":
                    cv2.drawMarker(img, (x, y), (255, 255, 255), cv2.MARKER_TILTED_CROSS, 14, 2)
                else:
                    cv2.circle(img, (x, y), 6, (0, 255, 255), 2)
            cv2.imwrite(os.path.join(a.out, f"rite_{r['id']}.png"), img)
    print(f"sheets written to {a.out}")


if __name__ == "__main__":
    main()
