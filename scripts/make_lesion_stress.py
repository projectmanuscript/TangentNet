"""Lesion stress cohort."""

from __future__ import annotations

import argparse
import json
import os
import sys

import cv2
import numpy as np
from scipy import ndimage as ndi

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from tangentnet.data import load_index, load_record, save_record

FIELDS_KEEP = (
    "rgb",
    "fov",
    "gt",
    "vessel",
    "angles",
    "radius",
    "w_o",
    "w_r",
    "junction_disc",
    "skeleton",
    "endpoints",
    "junctions",
)


def lesion_bank(idrid_cache, kind, min_area, max_req):
    bank = []
    for r in load_index(idrid_cache):
        rec = load_record(idrid_cache, r["id"])
        m = rec.get(f"les_{kind}")
        if m is None or not m.any():
            continue
        rgb = rec["rgb"].astype(np.float32)
        bg = cv2.medianBlur(rec["rgb"], 31).astype(np.float32)  # local background
        n, lab, st, _ = cv2.connectedComponentsWithStats((m > 0).astype(np.uint8), connectivity=8)
        for i in range(1, n):
            area = st[i, cv2.CC_STAT_AREA]
            req = np.sqrt(area / np.pi)
            if area < min_area or req > max_req:
                continue
            x, y, w, h = st[i, :4]
            pad = int(np.ceil(req)) + 4
            y0, y1, x0, x1 = (
                max(0, y - pad),
                min(m.shape[0], y + h + pad),
                max(0, x - pad),
                min(m.shape[1], x + w + pad),
            )
            cm = lab[y0:y1, x0:x1] == i
            ratio = np.clip(rgb[y0:y1, x0:x1] / np.maximum(bg[y0:y1, x0:x1], 1), 0.05, 1.0)
            bank.append(dict(src=r["id"], kind=kind, mask=cm, ratio=ratio, req=float(req)))
    return bank


def optic_disc(rgb, fov):
    lum = cv2.GaussianBlur(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), (0, 0), 15).astype(np.float32)
    thr = np.percentile(lum[fov > 0], 99.5)
    m = (lum >= thr) & (fov > 0)
    n, lab, st, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8), connectivity=8)
    if n <= 1:
        return np.zeros_like(m)
    disc = lab == 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
    return ndi.binary_dilation(disc, iterations=60)


def paste(rgb, les, cy, cx):
    """Blend the lesion's ratio map at centre (cy, cx) with a feathered alpha."""
    H, W = rgb.shape[:2]
    h, w = les["mask"].shape
    my, mx = np.argwhere(les["mask"]).mean(0)
    y0, x0 = int(round(cy - my)), int(round(cx - mx))
    if y0 < 0 or x0 < 0 or y0 + h > H or x0 + w > W:
        return None, None
    alpha = cv2.GaussianBlur(les["mask"].astype(np.float32), (0, 0), 1.0)
    alpha = np.maximum(alpha, les["mask"].astype(np.float32))[..., None]
    out = rgb.astype(np.float32).copy()
    reg = out[y0 : y0 + h, x0 : x0 + w]
    out[y0 : y0 + h, x0 : x0 + w] = reg * (1 - alpha) + reg * les["ratio"] * alpha
    placed = np.zeros((H, W), bool)
    placed[y0 : y0 + h, x0 : x0 + w] = les["mask"]
    return np.clip(out, 0, 255).astype(np.uint8), placed


def build_one(rec, rid, banks, counts, rng, log):
    fov = rec["fov"] > 0
    vessel = rec["gt"] > 0
    inner = ndi.distance_transform_edt(np.pad(fov, 1))[1:-1, 1:-1] > 20
    allowed = inner & ~optic_disc(rec["rgb"], rec["fov"])
    d_vessel = ndi.distance_transform_edt(~vessel)
    skel = rec["skeleton"] > 0
    rad = rec["radius"].astype(np.float32)
    occupied = np.zeros_like(fov)
    rgb = rec["rgb"].copy()
    masks = {k: np.zeros(fov.shape, np.uint8) for k in counts}
    lesions = []
    for kind, n in counts.items():
        for i in range(n):
            placement = "on" if i < n // 2 else "off"
            for _ in range(400):
                les = banks[kind][rng.integers(len(banks[kind]))]
                req = les["req"]
                if placement == "on":
                    cand = np.argwhere(skel & allowed & (rad <= req))
                else:
                    gap = max(2 * req, 4.0 if kind == "MA" else 0.0)
                    cand = np.argwhere(allowed & (d_vessel >= gap + req + 1))
                if not len(cand):
                    continue
                cy, cx = cand[rng.integers(len(cand))]
                new, placed = paste(rgb, les, cy, cx)
                if new is None or (placed & occupied).any() or (placed & ~allowed).any():
                    continue
                dist_boundary = float(d_vessel[placed].min()) if placement == "off" else 0.0
                if placement == "off" and dist_boundary < max(2 * req, 4.0 if kind == "MA" else 0.0):
                    continue
                rgb = new
                occupied |= ndi.binary_dilation(placed, iterations=2)
                masks[kind][placed] = 1
                lesions.append(
                    dict(
                        source=les["src"],
                        type="haemorrhage" if kind == "HE" else "microaneurysm",
                        eq_radius=req,
                        centre=[int(cy), int(cx)],
                        dist_to_vessel=dist_boundary,
                        placement=placement,
                    )
                )
                break
            else:
                log.append(f"{rid}: could not place {kind} {i} ({placement})")
    return rgb, masks, lesions


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fives", required=True)
    ap.add_argument("--split", required=True)
    ap.add_argument("--idrid", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--clean_out", required=True)
    ap.add_argument("--n_he", type=int, default=6)
    ap.add_argument("--n_ma", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n_images", type=int, default=50)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    index = {r["id"]: r for r in load_index(a.fives)}
    test = json.load(open(a.split))["test"]
    base = [i for i in test if index[i]["cls"] == "normal"][: a.n_images]
    banks = dict(HE=lesion_bank(a.idrid, "HE", 12, 40), MA=lesion_bank(a.idrid, "MA", 2, 4))
    print(
        f"lesion bank: {len(banks['HE'])} haemorrhages, {len(banks['MA'])} microaneurysms; {len(base)} base images"
    )
    counts = dict(HE=a.n_he, MA=a.n_ma)
    os.makedirs(a.out, exist_ok=True)
    os.makedirs(a.clean_out, exist_ok=True)
    idx_s, idx_c, all_les, log = [], [], {}, []
    for rid in base:
        rec = load_record(a.fives, rid)
        keep = {k: rec[k] for k in FIELDS_KEEP if k in rec}
        save_record(a.clean_out, rid, keep)
        rgb, masks, lesions = build_one(rec, rid, banks, counts, rng, log)
        stress = dict(keep, rgb=rgb, les_HE=masks["HE"], les_MA=masks["MA"])
        save_record(a.out, rid, stress)
        all_les[rid] = lesions
        meta = dict(index[rid])
        idx_s.append(dict(meta, has_lesions=True))
        idx_c.append(meta)
    json.dump(idx_s, open(os.path.join(a.out, "index.json"), "w"), indent=1)
    json.dump(idx_c, open(os.path.join(a.clean_out, "index.json"), "w"), indent=1)
    json.dump(
        dict(counts=counts, seed=a.seed, lesions=all_les, log=log),
        open(os.path.join(a.out, "lesions.json"), "w"),
        indent=1,
    )
    print(
        f"wrote {len(base)} composites to {a.out} and clean pairs to {a.clean_out}; {len(log)} placement failures"
    )


if __name__ == "__main__":
    main()
