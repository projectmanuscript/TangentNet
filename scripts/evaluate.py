"""Predict and score one model on one cohort."""

from __future__ import annotations

import argparse
import json
import os
import sys
from multiprocessing import Pool

import numpy as np
import pandas as pd
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from tangentnet.data import load_index, load_record, prepare_input, to_tensor_input
from tangentnet.infer import predict
from tangentnet.metrics import build_gt_cache, compute_all, reliability
from tangentnet.model import build_model
from tangentnet.targets.v2 import render_bins

GTC_KEYS_ARR = (
    "fov",
    "region",
    "gt",
    "gt_skel",
    "gt_dil",
    "wins",
    "gt_betti",
    "gt2_dil",
    "ends",
    "angles",
    "radius",
    "junction_disc",
    "lesion",
)


def select_ids(cache, which, split=None):
    index = load_index(cache)
    if which == "all":
        return [r["id"] for r in index]
    known = {r["id"] for r in index}
    if split and os.path.exists(split):
        s = json.load(open(split))
        if which in s and set(s[which]) <= known:
            return s[which]
    if which in ("train", "val", "test"):
        return [r["id"] for r in index if r.get("split") == which]
    return which.split(",")


def gtc_path(cache, rid):
    return os.path.join(cache, "gtcache", f"{rid}.npz")


def _build_one(args):
    cache, rid = args
    rec = load_record(cache, rid)
    if "gt" not in rec:
        return rid, False
    c = build_gt_cache(rec)
    arrs = {k: c[k] for k in GTC_KEYS_ARR if k in c}
    arrs["junctions_json"] = np.array(json.dumps(c["junctions"]))
    np.savez_compressed(gtc_path(cache, rid), **arrs)
    return rid, True


def build_gtcache(cache, ids, workers):
    os.makedirs(os.path.join(cache, "gtcache"), exist_ok=True)
    todo = [(cache, r) for r in ids if not os.path.exists(gtc_path(cache, r))]
    with Pool(workers) as p:
        for rid, ok in p.imap_unordered(_build_one, todo):
            print(rid, "ok" if ok else "no vessel label")


def load_gtc(cache, rid):
    z = np.load(gtc_path(cache, rid), allow_pickle=False)
    c = {k: z[k] for k in z.files if k != "junctions_json"}
    c["junctions"] = json.loads(str(z["junctions_json"]))
    for k in ("fov", "region", "gt", "gt_skel", "gt_dil", "gt2_dil", "lesion"):
        if k in c:
            c[k] = c[k].astype(bool)
    return c


def _score_one(args):
    cache, rid, pred_file, thr, lesion_cohort, zone_lesion_cache = args
    z = np.load(pred_file)
    prob = z["prob"].astype(np.float32)
    o = z["o"].astype(np.float32) if "o" in z.files else None
    r = z["r"].astype(np.float32) if "r" in z.files else None
    extras = {}
    if lesion_cohort:
        rec = load_record(cache, rid)
        fov = rec["fov"] > 0
        les = np.zeros(fov.shape, bool)
        for k in ("les_MA", "les_HE"):
            if k in rec:
                les |= rec[k] > 0
        from tangentnet.metrics import lesion_fp_rate

        row = dict(lesion_fp_rate=lesion_fp_rate((prob >= thr) & fov, les, None, erode=2))
        return rid, row, extras
    gtc = load_gtc(cache, rid)
    if zone_lesion_cache:
        gz = load_gtc(zone_lesion_cache, rid)
        if "lesion" in gz:
            gtc["lesion"] = gz["lesion"]
    row, ex = compute_all(prob, thr, gtc, o, r)
    extras["crossings"] = ex["crossings"]
    return rid, row, extras


def run_predictions(run, cache, ids, name, infer=None, device=None, amp=True):
    cfg = json.load(open(os.path.join(run, "config.json")))
    thr_info = json.load(open(os.path.join(run, "threshold.json")))
    infer = infer or thr_info.get("infer", "whole")
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    cfg = dict(cfg, pretrained=0)
    model = build_model(cfg).to(dev)
    ck = torch.load(os.path.join(run, "best.pt"), map_location=dev, weights_only=False)
    model.load_state_dict(ck["model"])
    model.eval()
    out_dir = os.path.join(run, "pred", name)
    os.makedirs(out_dir, exist_ok=True)
    for rid in ids:
        f = os.path.join(out_dir, f"{rid}.npz")
        if os.path.exists(f):
            continue
        rec = load_record(cache, rid)
        p, o, r = predict(
            model, to_tensor_input(prepare_input(rec["rgb"])), infer, amp and dev.type == "cuda"
        )
        d = dict(prob=p.astype(np.float16))
        if o is not None:
            d["o"], d["r"] = o.astype(np.float16), r.astype(np.float16)
        np.savez_compressed(f, **d)
    return out_dir, thr_info["threshold"]


def head_check(run, cache, ids, pred_dir):
    """Step 2 head check on validation, A5 seed 0."""
    rel = [np.zeros(10), np.zeros(10), np.zeros(10)]
    rows = []
    K = json.load(open(os.path.join(run, "config.json"))).get("K", 12)
    for rid in ids:
        z = np.load(os.path.join(pred_dir, f"{rid}.npz"))
        if "o" not in z.files:
            return None
        gtc = load_gtc(cache, rid)
        from tangentnet.metrics import geometry

        rows.append(geometry(z["o"].astype(np.float32), z["r"].astype(np.float32), gtc))
        rec = load_record(cache, rid)
        o_star = render_bins(rec["angles"].astype(np.float32), K)
        m = rec["vessel"] > 0
        for i, v in enumerate(reliability(z["o"].astype(np.float32), o_star, m)):
            rel[i] += v
    df = pd.DataFrame(rows)
    res = dict(
        angle_err_median_deg=float(df["angle_err_deg"].median()),
        radius_err_px=float(df["radius_mae_px"].mean()),
        junction_two_bins_share=float(df["junction_two_bins_share"].mean()),
        segment_two_bins_share_control=float(df["segment_two_bins_share"].mean())
        if "segment_two_bins_share" in df
        else None,
        reliability=dict(
            pred=(rel[0] / np.maximum(rel[2], 1)).tolist(),
            obs=(rel[1] / np.maximum(rel[2], 1)).tolist(),
            n=rel[2].tolist(),
        ),
    )
    res["pass"] = dict(
        angle=res["angle_err_median_deg"] < 10,
        radius=res["radius_err_px"] < 0.7,
        junction=res["junction_two_bins_share"] >= 0.5,
    )
    return res


def score(cache, ids, pred_dir, thr, out_csv, workers, lesion_cohort=False, zone_cache=None):
    jobs = [(cache, rid, os.path.join(pred_dir, f"{rid}.npz"), thr, lesion_cohort, zone_cache) for rid in ids]
    rows, cross = [], []
    with Pool(workers) as p:
        for rid, row, ex in p.imap_unordered(_score_one, jobs):
            rows.append(dict(id=rid, **row))
            for c in ex.get("crossings", []):
                cross.append(dict(id=rid, **c))
    df = pd.DataFrame(rows).sort_values("id")
    index = {r["id"]: r for r in load_index(cache)}
    df.insert(1, "cls", [index.get(i, {}).get("cls") for i in df["id"]])
    os.makedirs(os.path.dirname(out_csv), exist_ok=True)
    df.to_csv(out_csv, index=False)
    if cross:
        pd.DataFrame(cross).to_csv(out_csv.replace(".csv", "_crossings.csv"), index=False)
    print(f"{out_csv}: {len(df)} images")
    print(df.drop(columns=["id", "cls"]).mean(numeric_only=True).round(4).to_string())
    return df


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=["gtcache", "run", "observer2"])
    ap.add_argument("--cache", required=True)
    ap.add_argument("--ids", default="all")
    ap.add_argument("--split", default=None)
    ap.add_argument("--run")
    ap.add_argument("--name", default=None)
    ap.add_argument("--infer", default=None, choices=[None, "whole", "tiled"])
    ap.add_argument(
        "--workers",
        type=int,
        default=int(os.environ.get("TANGENTNET_WORKERS", max(1, min(6, (os.cpu_count() or 2) - 1)))),
    )
    ap.add_argument("--lesion_cohort", action="store_true")
    ap.add_argument(
        "--pairs_of", default=None, help="stress cohort cache whose lesion zones apply (clean pairs)"
    )
    ap.add_argument("--head_check", action="store_true")
    ap.add_argument("--device", default=None)
    ap.add_argument("--out_root", default=os.path.join(ROOT, "results_eval"))
    a = ap.parse_args()
    ids = select_ids(a.cache, a.ids, a.split)
    name = a.name or os.path.basename(os.path.normpath(a.cache))

    if a.what == "gtcache":
        build_gtcache(a.cache, ids, a.workers)
        return
    if not a.lesion_cohort:
        build_gtcache(a.cache, ids, a.workers)
    if a.what == "observer2":
        pred_dir = os.path.join(a.out_root, "observer2", "pred", name)
        os.makedirs(pred_dir, exist_ok=True)
        for rid in ids:
            rec = load_record(a.cache, rid)
            if "gt2" in rec:
                np.savez_compressed(os.path.join(pred_dir, f"{rid}.npz"), prob=rec["gt2"].astype(np.float16))
        ids = [r for r in ids if os.path.exists(os.path.join(pred_dir, f"{r}.npz"))]
        score(
            a.cache,
            ids,
            pred_dir,
            0.5,
            os.path.join(a.out_root, "observer2", "eval", f"{name}.csv"),
            a.workers,
        )
        return
    pred_dir, thr = run_predictions(a.run, a.cache, ids, name, a.infer, a.device)
    if a.head_check:
        res = head_check(a.run, a.cache, ids, pred_dir)
        json.dump(res, open(os.path.join(a.run, "head_check.json"), "w"), indent=1)
        print(json.dumps({k: v for k, v in res.items() if k != "reliability"}, indent=1))
        return
    score(
        a.cache,
        ids,
        pred_dir,
        thr,
        os.path.join(a.run, "eval", f"{name}.csv"),
        a.workers,
        lesion_cohort=a.lesion_cohort,
        zone_cache=a.pairs_of,
    )


if __name__ == "__main__":
    main()
