"""Paired bootstrap (seeds resampled) and Holm over the four primary comparisons."""

import argparse
import glob
import json
import os
import re
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from tangentnet.stats import bootstrap_ci_single, bootstrap_diff, holm

PRIMARY = [
    ("a5", "b3", "clDice"),
    ("a5", "b3", "betti0_err"),
    ("a5", "b1", "clDice"),
    ("a5", "b1", "betti0_err"),
]
METRICS = [
    "clDice",
    "betti0_err",
    "betti1_err",
    "betti1_excess",
    "betti1_missing",
    "junction_F1",
    "junction_type_F1",
    "crossing_recall",
    "extension_px",
    "fragment_px",
    "ext_obs2_px",
    "ext_none_px",
    "ext_obs2_ratio",
    "lesion_fp_rate",
    "recall_under",
    "recall_near",
    "recall_far",
    "skel_recall",
    "skel_precision",
    "F1",
    "SE",
    "SP",
    "MCC",
    "AUC",
    "AUPRC",
    "angle_err_deg",
    "radius_mae_px",
    "end_recall_0_4",
    "end_recall_4_8",
    "end_recall_8_16",
    "end_recall_far32",
]


A2_ALL_SEEDS = True


def main_seeds(data):
    p = os.path.join(ROOT, "configs", "decisions.json")
    extra = json.load(open(p)).get("extra_seeds", {}) if os.path.exists(p) else {}
    removed = {}
    if A2_ALL_SEEDS:
        return data, removed
    if extra.get("a2") is not True:
        for cohort, per in data.get("a2", {}).items():
            for s in [s for s in per if s != 0]:
                removed.setdefault(cohort, {})[s] = per.pop(s)
    return data, removed


def load(runs_dir):
    out = {}
    for d in sorted(glob.glob(os.path.join(runs_dir, "*_s*"))):
        m = re.match(r"(.+)_s(\d+)$", os.path.basename(d))
        if not m:
            continue
        for f in glob.glob(os.path.join(d, "eval", "*.csv")):
            cohort = os.path.basename(f)[:-4]
            if not re.match(r"^[a-z0-9_]+$", cohort) or cohort.endswith(
                ("_crossings", "_error_types", "_patterns", "_zones")
            ):
                continue
            out.setdefault(m.group(1), {}).setdefault(cohort, {})[int(m.group(2))] = pd.read_csv(f)
    return out


def matrix(per_seed, metric, ids):
    cols = []
    for s in sorted(per_seed):
        df = per_seed[s].set_index("id")
        if metric not in df:
            return None
        cols.append(df.reindex(ids)[metric].to_numpy(float))
    return np.stack(cols, 1)


def compare(data, a, b, cohort, metric, cls=None, n_boot=10000):
    if cohort not in data.get(a, {}) or cohort not in data.get(b, {}):
        return None
    da, db = data[a][cohort], data[b][cohort]
    ref = next(iter(da.values()))
    ids = ref["id"].tolist() if cls is None else ref.loc[ref["cls"] == cls, "id"].tolist()
    A, B = matrix(da, metric, ids), matrix(db, metric, ids)
    if A is None or B is None:
        return None
    r = bootstrap_diff(A, B, n_boot, seed=0)
    return dict(
        model=a,
        vs=b,
        cohort=cohort,
        cls=cls or "all",
        metric=metric,
        seeds_a=A.shape[1],
        seeds_b=B.shape[1],
        **r,
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", default=os.path.join(ROOT, "runs"))
    ap.add_argument("--observer2", default=os.path.join(ROOT, "results_eval", "observer2", "eval"))
    ap.add_argument("--out", default=os.path.join(ROOT, "results_eval", "stats"))
    ap.add_argument("--n_boot", type=int, default=10000)
    ap.add_argument("--primary_cohort", default="fives_test")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    data, _ = main_seeds(load(a.runs))  # A2: seed 0 only (DECISIONS 20)
    print("models found:", {m: {c: sorted(s) for c, s in v.items()} for m, v in data.items()})

    prim = [compare(data, x, y, a.primary_cohort, m, n_boot=a.n_boot) for x, y, m in PRIMARY]
    prim = [p for p in prim if p]
    if len(prim) == 4:
        sig, adj = holm([p["p"] for p in prim])
        for p, s, q in zip(prim, sig, adj):
            p["holm_significant"], p["p_holm"] = bool(s), float(q)
    pd.DataFrame(prim).to_csv(os.path.join(a.out, "primary.csv"), index=False)
    print(pd.DataFrame(prim).round(4).to_string(index=False) if prim else "primary comparisons: runs missing")

    rows = []
    cohorts = sorted({c for m in data.values() for c in m})
    for cohort in cohorts:
        ref_model = "a5" if cohort in data.get("a5", {}) else None
        if not ref_model:
            continue
        ref = next(iter(data["a5"][cohort].values()))
        small = len(ref) < 30
        classes = [None] + (
            sorted(ref["cls"].dropna().unique()) if "cls" in ref and ref["cls"].nunique() > 1 else []
        )
        pairs = [("a5", o) for o in sorted(data) if o != "a5"]
        pairs += [(o, ref_b) for ref_b in ("b3", "b1") for o in sorted(data) if o not in (ref_b, "a5")]
        for x, y in pairs:
            for cls in classes:
                for metric in METRICS:
                    r = compare(data, x, y, cohort, metric, cls, a.n_boot)
                    if r:
                        if small:
                            r["p"] = np.nan
                            r["note"] = "percentile bootstrap interval, n < 30"
                        elif min(r["seeds_a"], r["seeds_b"]) == 1:
                            r["p"] = np.nan
                            r["note"] = "single-seed model: interval only (other model's seeds resampled)"
                        else:
                            r["note"] = "exploratory (unadjusted p)"
                        rows.append(r)
    pd.DataFrame(rows).to_csv(os.path.join(a.out, "secondary.csv"), index=False)

    obs = []
    for f in glob.glob(os.path.join(a.observer2, "*.csv")):
        df = pd.read_csv(f)
        for metric in ("F1", "clDice", "betti0_err", "extension_px"):
            if metric in df:
                obs.append(
                    dict(
                        cohort=os.path.basename(f)[:-4],
                        metric=metric,
                        **bootstrap_ci_single(df[metric].to_numpy(float), a.n_boot, 0),
                    )
                )
    pd.DataFrame(obs).to_csv(os.path.join(a.out, "observer2.csv"), index=False)
    print(f"wrote {a.out}/primary.csv, secondary.csv ({len(rows)} rows), observer2.csv ({len(obs)} rows)")


if __name__ == "__main__":
    main()
