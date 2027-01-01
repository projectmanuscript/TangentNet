"""Target agreement on real masks."""

import argparse
import json
import os
import sys
from multiprocessing import Pool

import numpy as np
import pandas as pd
from scipy import ndimage as ndi
from skimage.feature import structure_tensor

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from tangentnet.data import load_index, load_record
from tangentnet.eval.vessel_analysis import merge_junctions
from tangentnet.metrics import match_junctions
from tangentnet.targets.graph import build_graph
from tangentnet.targets.v2 import angle_diff, compute_targets_v2


def structure_tensor_angle(mask, sigma=2.0, rho=2.0):
    Arr, Arc, Acc = structure_tensor(mask.astype(float), sigma=rho, mode="constant", order="rc")
    grad = 0.5 * np.arctan2(2 * Arc, Acc - Arr)
    return np.mod(grad + np.pi / 2, np.pi)


def observers_one(args):
    cache, rid = args
    rec = load_record(cache, rid)
    if "gt2" not in rec:
        return None
    fov = rec["fov"] > 0
    t1 = compute_targets_v2(rec["gt"] * fov, fov)
    t2 = compute_targets_v2(rec["gt2"] * fov, fov)
    s1, s2 = t1["skeleton"] > 0, t2["skeleton"] > 0
    d2, (iy, ix) = ndi.distance_transform_edt(~s2, return_indices=True)
    sel = s1 & (d2 <= 1) & ~t1["junction_disc"]
    sel &= ~t2["junction_disc"][iy, ix]
    a1 = t1["angles"][..., 0][sel]
    a2 = t2["angles"][..., 0][iy[sel], ix[sel]]
    ok = ~(np.isnan(a1) | np.isnan(a2))
    ang = np.degrees(angle_diff(a1[ok], a2[ok]))
    rad = np.abs(t1["radius"][sel] - t2["radius"][iy[sel], ix[sel]])
    j1, j2 = merge_junctions(t1["junctions"]), merge_junctions(t2["junctions"])
    m = match_junctions(j1, j2)
    agree = [j1[i]["kind"] == j2[k]["kind"] for i, k in m]
    return dict(id=rid, ang=ang, rad=rad, agree=agree)


def structure_one(args):
    cache, rid = args
    rec = load_record(cache, rid)
    v = rec["vessel"] > 0
    ang = rec["angles"].astype(np.float32)
    interior = (rec["skeleton"] > 0) & np.isnan(ang[..., 1]) & (rec["junction_disc"] == 0)
    st = structure_tensor_angle(v)
    d = np.degrees(angle_diff(st[interior], ang[..., 0][interior]))
    return d[~np.isnan(d)]


def classes_one(args):
    cache, rid = args
    rec = load_record(cache, rid)
    G = build_graph(rec["vessel"])
    sk = (rec["skeleton"] > 0) & (rec["junction_disc"] == 0) & (rec["vessel"] > 0)
    L = float(sk.sum())
    amb = float((sk & (rec["w_r"] == 0)).sum())
    radii = [np.median(np.maximum(G.dt[b.coords[:, 0], b.coords[:, 1]] - 0.25, 0.5)) for b in G.branches]
    js = merge_junctions([dict(centroid=j.centroid, kind=j.kind) for j in G.junctions if j.kind != "other"])
    return dict(
        id=rid,
        ambiguous_share=amb / max(L, 1),
        crossings=sum(j["kind"] == "crossing" for j in js),
        bifurcations=sum(j["kind"] == "bifurcation" for j in js),
        median_radius=float(np.median(radii)) if radii else np.nan,
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=["observers", "structure", "classes"])
    ap.add_argument("--cache", required=True)
    ap.add_argument("--split", default=None)
    ap.add_argument("--ids", default=None, help="comma list (e.g. the 20 DRIVE test ids)")
    ap.add_argument(
        "--workers",
        type=int,
        default=int(os.environ.get("TANGENTNET_WORKERS", max(1, min(6, (os.cpu_count() or 2) - 1)))),
    )
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    index = load_index(a.cache)
    if a.ids:
        ids = a.ids.split(",")
    elif a.split:
        s = json.load(open(a.split))
        ids = s["train"] + s["val"]  # never the test masks
    else:
        ids = [r["id"] for r in index if r.get("split") != "train" or a.what == "observers"]
    jobs = [(a.cache, i) for i in ids]
    with Pool(a.workers) as p:
        if a.what == "observers":
            res = [r for r in p.map(observers_one, jobs) if r]
            ang = np.concatenate([r["ang"] for r in res])
            rad = np.concatenate([r["rad"] for r in res])
            agree = sum((r["agree"] for r in res), [])
            out = dict(
                images=len(res),
                angle_median=float(np.median(ang)),
                angle_p90=float(np.percentile(ang, 90)),
                radius_abs_median=float(np.median(rad)),
                junction_type_agreement=float(np.mean(agree)) if agree else None,
                matched_junctions=len(agree),
            )
        elif a.what == "structure":
            d = np.concatenate(p.map(structure_one, jobs))
            out = dict(
                images=len(ids),
                pixels=int(len(d)),
                median_diff_deg=float(np.median(d)),
                p90_diff_deg=float(np.percentile(d, 90)),
                check_under_3deg=bool(np.median(d) < 3),
            )
        else:
            df = pd.DataFrame(p.map(classes_one, jobs))
            cls = {r["id"]: r["cls"] for r in index}
            df["cls"] = df["id"].map(cls)
            g = df.groupby("cls")[["ambiguous_share", "crossings", "bifurcations", "median_radius"]].mean()
            print(g.round(3).to_string())
            out = dict(
                per_class=g.round(4).to_dict(orient="index"),
                check_ambiguous_under_10pct=bool((g["ambiguous_share"] < 0.10).all()),
            )
    print(json.dumps(out, indent=1))
    if a.out:
        json.dump(out, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
