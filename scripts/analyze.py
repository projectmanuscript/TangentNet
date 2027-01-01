"""Explain the failures."""

import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy import ndimage as ndi

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from tangentnet.data import load_index, load_record
from tangentnet.eval.failure import ERROR_CLASSES, error_types, haemorrhage_patterns
from tangentnet.metrics import dist_to, lesion_fp_rate


def pred_of(run, name, rid):
    z = np.load(os.path.join(run, "pred", name, f"{rid}.npz"))
    return {k: z[k].astype(np.float32) for k in z.files}


def thr_of(run):
    return json.load(open(os.path.join(run, "threshold.json")))["threshold"]


def cmd_errors(a):
    thr = thr_of(a.run)
    rows = []
    for r in load_index(a.cache):
        rec = load_record(a.cache, r["id"])
        if "gt" not in rec or not os.path.exists(os.path.join(a.run, "pred", a.name, f"{r['id']}.npz")):
            continue
        p = pred_of(a.run, a.name, r["id"])["prob"] >= thr
        les = None
        if "les_HE" in rec or "les_MA" in rec:
            les = (rec.get("les_HE", 0) > 0) | (rec.get("les_MA", 0) > 0)
        for e in error_types(p, rec["gt"], rec["fov"], lesion=les):
            rows.append(dict(id=r["id"], **e))
    df = pd.DataFrame(rows).sort_values("size", ascending=False)
    top = df.head(a.top)
    tab = top.groupby(["cls", "kind"]).size().unstack(fill_value=0).reindex(ERROR_CLASSES, fill_value=0)
    out = os.path.join(a.run, "eval", f"{a.name}_error_types.csv")
    df.to_csv(out, index=False)
    print(f"{a.top} largest error components ({out}):\n{tab.to_string()}")


def cmd_haemorrhage(a):
    thr = thr_of(a.run)
    rows = []
    for r in load_index(a.cache):
        rec = load_record(a.cache, r["id"])
        if rec.get("les_HE") is None or not os.path.exists(
            os.path.join(a.run, "pred", a.name, f"{r['id']}.npz")
        ):
            continue
        P = pred_of(a.run, a.name, r["id"])
        if "o" not in P:
            sys.exit("this run has no orientation head")
        pred = (P["prob"] >= thr) & (rec["fov"] > 0)
        lab, _ = ndi.label(rec["les_HE"] > 0, structure=np.ones((3, 3)))
        for les in haemorrhage_patterns(P["o"], rec["les_HE"]):
            m = lab == les["label"]
            rows.append(
                dict(
                    id=r["id"],
                    **{k: v for k, v in les.items() if k != "centroid"},
                    lesion_fp_rate=lesion_fp_rate(pred, m, None, erode=2),
                )
            )
    df = pd.DataFrame(rows)
    df["size"] = pd.cut(df["eq_radius"], [4, 8, 16, np.inf], right=False, labels=["4-8", "8-16", ">16"])
    share = pd.crosstab(df["size"], df["pattern"], normalize="index")
    fp = df.groupby("pattern")["lesion_fp_rate"].mean()
    df.to_csv(os.path.join(a.run, "eval", f"{a.name}_haemorrhage_patterns.csv"), index=False)
    print(
        "share of patterns by size:\n",
        share.round(3).to_string(),
        "\n\nlesion FP rate by pattern:\n",
        fp.round(4).to_string(),
    )


def cmd_crossings(a):
    f = os.path.join(a.run, "eval", f"{a.name}_crossings.csv")
    df = pd.read_csv(f).dropna(subset=["angle"])
    df["angle_bin"] = pd.cut(df["angle"], [0, 20, 45, 90.01], right=False, labels=["<20", "20-45", ">45"])
    print(
        df.groupby("angle_bin")["hit"]
        .agg(["mean", "count"])
        .rename(columns={"mean": "crossing_recall"})
        .to_string()
    )


def cmd_ends(a):
    df = pd.read_csv(os.path.join(a.run, "eval", f"{a.name}.csv"))
    cols = [c for c in df.columns if c.startswith("end_recall_")]
    print(df[cols].mean().round(4).to_string())


def cmd_zones(a):
    thr = thr_of(a.run)
    les_info = json.load(open(os.path.join(a.stress, "lesions.json")))["lesions"]
    rows = []
    for rid, lesions in les_info.items():
        rec = load_record(a.stress, rid)
        fov = rec["fov"] > 0
        gs = (rec["skeleton"] > 0) & fov
        ps = pred_of(a.run, a.name_stress, rid)["prob"] >= thr
        pc = pred_of(a.run, a.name_clean, rid)["prob"] >= thr
        rs, rc = dist_to(ps & fov) <= 2, dist_to(pc & fov) <= 2
        allL = (rec["les_HE"] > 0) | (rec["les_MA"] > 0)
        lab, _ = ndi.label(allL, structure=np.ones((3, 3)))
        far = dist_to(allL) > 30
        for L in lesions:
            k = lab[L["centre"][0], L["centre"][1]]
            if k == 0:
                continue
            m = lab == k
            dl = dist_to(m)
            for zone, sel in (("under", m), ("near", (dl > 0) & (dl <= 10))):
                s = gs & sel
                if s.any():
                    rows.append(
                        dict(
                            id=rid,
                            type=L["type"],
                            eq_radius=L["eq_radius"],
                            placement=L["placement"],
                            zone=zone,
                            n=int(s.sum()),
                            recall_stress=float(rs[s].mean()),
                            recall_clean=float(rc[s].mean()),
                        )
                    )
        s = gs & far
        if s.any():
            rows.append(
                dict(
                    id=rid,
                    type="all",
                    eq_radius=np.nan,
                    placement="all",
                    zone="far",
                    n=int(s.sum()),
                    recall_stress=float(rs[s].mean()),
                    recall_clean=float(rc[s].mean()),
                )
            )
    df = pd.DataFrame(rows)
    df["delta"] = df["recall_clean"] - df["recall_stress"]
    df["size"] = pd.cut(
        df["eq_radius"], [0, 4, 8, 16, np.inf], right=False, labels=["<4", "4-8", "8-16", ">16"]
    )
    df.to_csv(os.path.join(a.run, "eval", "stress_zones.csv"), index=False)
    for by in (["zone"], ["zone", "type"], ["zone", "size"], ["zone", "placement"]):
        print(
            df.groupby(by, observed=True)[["recall_clean", "recall_stress", "delta"]]
            .mean()
            .round(4)
            .to_string(),
            "\n",
        )


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=["errors", "haemorrhage", "crossings", "ends", "zones"])
    ap.add_argument("--run", required=True)
    ap.add_argument("--cache")
    ap.add_argument("--name")
    ap.add_argument("--top", type=int, default=50)
    ap.add_argument("--stress")
    ap.add_argument("--name_stress", default="stress")
    ap.add_argument("--name_clean", default="stress_clean")
    a = ap.parse_args()
    dict(
        errors=cmd_errors,
        haemorrhage=cmd_haemorrhage,
        crossings=cmd_crossings,
        ends=cmd_ends,
        zones=cmd_zones,
    )[a.what](a)


if __name__ == "__main__":
    main()
