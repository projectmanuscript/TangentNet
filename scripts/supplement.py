"""Supplementary analysis."""

from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import re
import subprocess
import sys
import time
from datetime import datetime, timedelta, timezone
from multiprocessing import Pool

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from compare import PRIMARY, load as load_runs, main_seeds, matrix
from paper import (
    CACHE,
    LABEL,
    NAME,
    OI,
    RES,
    RUNS,
    SHORT,
    crossing_bins,
    fmt,
    runs_of,
    savefig,
    setup_mpl,
    thr_of,
    write,
)
from tangentnet.data import load_index, load_record
from tangentnet.stats import bootstrap_ci_single, bootstrap_diff, holm, icc_2_1

OUT = os.environ.get("TN_SUPP_OUT") or os.path.join(RES, "supplement")
IST = timezone(timedelta(hours=5, minutes=30))
AFTER = "exploratory, after the test pass"
EXTRA = ["a4", "a7", "a11", "b7"]
SEC = (
    "§ A4, A7, A11, B7: seeds 1–2 added after the test pass (DECISIONS 25). A2: seeds 1–2 were queued by a bug "
    "(DECISIONS 19) with the same recipe and scored in the test pass; reported at 3 seeds since DECISIONS 26."
)
MAIN5 = ["b1", "b2", "b3", "b8", "a5"]
TABLE1 = ["b1", "b2", "b3", "b7", "b8", "a11", "a5"]
ALL_MODELS = ["b1", "b2", "b3", "b7", "b8", "a11", "a5", "a2", "a4", "a6", "a7", "a5fb"]
COHORTS = ["fives_test", "synthetic_test", "stress", "stress_clean", "stare", "chase_db1", "hrf", "idrid"]
COHORT_NAME = dict(
    fives_test="FIVES test",
    synthetic_test="synthetic",
    stress="lesion stress",
    stress_clean="stress (clean)",
    stare="STARE",
    chase_db1="CHASE_DB1",
    hrf="HRF",
    idrid="IDRiD",
)
ARROW = {
    m: (
        "↑"
        if m
        in (
            "F1",
            "clDice",
            "AUPRC",
            "crossing_recall",
            "end_recall_0_4",
            "end_recall_4_8",
            "end_recall_8_16",
            "end_recall_far32",
            "recall_under",
            "recall_near",
            "recall_far",
        )
        else "↓"
    )
    for m in [
        "F1",
        "clDice",
        "AUPRC",
        "betti0_err",
        "betti1_err",
        "extension_px",
        "crossing_recall",
        "end_recall_0_4",
        "end_recall_4_8",
        "end_recall_8_16",
        "end_recall_far32",
        "lesion_fp_rate",
        "ext_obs2_px",
        "ext_none_px",
        "haem_fp",
        "ma_fp",
        "haem_fp_r8",
        "recall_under",
        "recall_near",
        "recall_far",
        "F1_obs2",
    ]
}
LBL = dict(
    LABEL,
    F1="F1",
    clDice="clDice",
    haem_fp="haemorrhage FP (stress)",
    ma_fp="microaneurysm FP (stress)",
    haem_fp_r8="haemorrhage FP, r ≥ 8 px (stress)",
    end_recall_0_4="recall 0–4 px from ends",
    end_recall_4_8="recall 4–8 px from ends",
    end_recall_8_16="recall 8–16 px from ends",
    end_recall_far32="recall > 32 px from ends",
    lesion_fp_rate="lesion FP",
    ext_obs2_px="extension on observer 2 (px)",
    ext_none_px="extension on neither observer (px)",
    F1_obs2="F1 vs observer 2",
    crossing_recall="crossing recall",
)


PCT = (
    "F1",
    "clDice",
)
_fmt_plain = fmt


def fmt(vals, metric=None, digits=None):  # noqa: F811
    if metric in PCT:
        return _fmt_plain(100 * np.asarray(vals, float), None, 2)
    return _fmt_plain(vals, metric, digits)


def dfmt(x, metric):
    if metric in PCT:
        return f"{100 * x:+.2f}"
    return f"{x:+.1f}" if metric and metric.endswith("_px") else f"{x:+.4f}"


def lb(m):
    return f"{LBL.get(m, m)}{' (%)' if m in PCT else ''} {ARROW.get(m, '')}".strip()


def d(*p):
    f = os.path.join(OUT, *p)
    os.makedirs(f, exist_ok=True)
    return f


def sh(cmd, **kw):
    return subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, **kw)


def ist(ts):
    return datetime.fromtimestamp(ts, IST).strftime("%Y-%m-%d %H:%M:%S IST")


def sha256(path, n=None):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:n] if n else h.hexdigest()


def load_data():
    data, _ = main_seeds(load_runs(RUNS))
    return data


def checks(a):
    out = d("checks")
    # A1 checksums against the frozen records and the tags
    rows, tag_cmp = [], {}
    for fr, tag in (
        ("frozen_runs.json", "final-v1"),
        ("frozen_runs_b2.json", "final-v2-b2"),
        ("frozen_runs_extra.json", "final-v3-seeds"),
    ):
        rec = json.load(open(os.path.join(ROOT, fr)))
        r = sh(["git", "show", f"{tag}:{fr}"])
        tag_cmp[fr] = dict(
            tag=tag,
            in_tag=r.returncode == 0,
            identical_to_tag=r.returncode == 0 and json.loads(r.stdout) == rec,
        )
        for e in rec["runs"]:
            run = e["run"]
            rd = os.path.join(RUNS, run)
            ck, th, cf = (os.path.join(rd, f) for f in ("best.pt", "threshold.json", "config.json"))
            cur_thr = json.load(open(th))["threshold"] if os.path.exists(th) else None
            cur_cfg = json.load(open(cf)) if os.path.exists(cf) else None
            rows.append(
                dict(
                    record=fr,
                    run=run,
                    checkpoint_sha16_recorded=e.get("checkpoint_sha"),
                    checkpoint_sha16_now=sha256(ck, 16) if os.path.exists(ck) else "missing",
                    checkpoint_match=os.path.exists(ck) and sha256(ck, 16) == e.get("checkpoint_sha"),
                    threshold_recorded=e.get("threshold"),
                    threshold_now=cur_thr,
                    threshold_match=cur_thr == e.get("threshold"),
                    config_match=cur_cfg == e.get("config") if e.get("config") is not None else None,
                    checkpoint_sha256=sha256(ck) if os.path.exists(ck) else "",
                    threshold_sha256=sha256(th) if os.path.exists(th) else "",
                    config_sha256=sha256(cf) if os.path.exists(cf) else "",
                )
            )
    ck = pd.DataFrame(rows)
    ck.to_csv(os.path.join(out, "checksums.csv"), index=False)
    json.dump(tag_cmp, open(os.path.join(out, "frozen_records_vs_tags.json"), "w"), indent=1)
    print(
        "checksums: mismatches",
        int((~ck[["checkpoint_match", "threshold_match"]].all(1)).sum()),
        "config mismatches",
        int((ck["config_match"] == False).sum()),  # noqa: E712 (pandas element-wise)
        tag_cmp,
    )

    frozen = {e["run"] for e in json.load(open(os.path.join(ROOT, "frozen_runs.json")))["runs"]}
    extra_fr = (
        {e["run"] for e in json.load(open(os.path.join(ROOT, "frozen_runs_extra.json")))["runs"]}
        if os.path.exists(os.path.join(ROOT, "frozen_runs_extra.json"))
        else set()
    )
    led = []
    for rd in sorted(glob.glob(os.path.join(RUNS, "*_s*"))):
        run = os.path.basename(rd)
        if run.startswith("_") or not re.match(r".+_s\d+$", run):
            continue
        for f in sorted(glob.glob(os.path.join(rd, "eval", "*.csv"))):
            c = os.path.basename(f)[:-4]
            if c.endswith(("_crossings", "_error_types", "_patterns", "_zones")):
                continue
            pdir = os.path.join(rd, "pred", c)
            preds = sorted(glob.glob(os.path.join(pdir, "*.npz")))
            phase = (
                "validation (not test)"
                if c.endswith("_val")
                else "frozen test pass"
                if run in frozen and not run.startswith("b2")
                else "B2, added after the test pass"
                if run.startswith("b2")
                else "extra seed, added after the test pass (DECISIONS 25)"
                if run in extra_fr
                else "B8: gap closing on B1's frozen test-pass probability maps (DECISIONS 12)"
                if run.startswith("b8")
                else "after the test pass (not frozen)"
            )
            led.append(
                dict(
                    model=run.rsplit("_s", 1)[0],
                    seed=int(run.rsplit("_s", 1)[1]),
                    run=run,
                    cohort=c,
                    n_images=len(pd.read_csv(f)),
                    scored_at=ist(os.path.getmtime(f)),
                    first_prediction_at=ist(min(os.path.getmtime(p) for p in preds)) if preds else "",
                    n_predictions=len(preds),
                    phase=phase,
                    eval_csv=os.path.relpath(f, ROOT),
                    predictions=os.path.relpath(pdir, ROOT) if preds else "",
                )
            )
    pd.DataFrame(led).to_csv(os.path.join(out, "test_pass_ledger.csv"), index=False)
    print("ledger rows:", len(led))

    from evaluate import head_check

    split = json.load(open(os.path.join(ROOT, "configs", "split_fives.json")))
    hc_new = head_check(
        os.path.join(RUNS, "a5_s0"),
        os.path.join(CACHE, "fives"),
        split["val"],
        os.path.join(RUNS, "a5_s0", "pred", "fives_val"),
    )
    hc_old = json.load(open(os.path.join(RUNS, "a5_s0", "head_check.json")))
    intro = sh(
        ["git", "log", "--format=%h %ci %s", "-S", "min_sep_deg", "--", "tangentnet/metrics.py"]
    ).stdout.strip()
    head = dict(
        criterion="tangentnet/metrics.py two_peaks(): a junction pixel counts as multi-orientation only if two "
        "circular local maxima of the 12 orientation bins exceed 0.5 and are at least 30 degrees apart; "
        "the same share on plain single-vessel centreline pixels is the control",
        is_old_two_bins_rule=False,
        criterion_in_code_since=intro.splitlines()[-1] if intro else "",
        head_check_json_written=ist(os.path.getmtime(os.path.join(RUNS, "a5_s0", "head_check.json"))),
        recorded=dict((k, hc_old[k]) for k in hc_old if k != "reliability"),
        rerun_on_validation={k: v for k, v in (hc_new or {}).items() if k != "reliability"},
        note="rerun from the saved A5 seed-0 validation predictions (runs/a5_s0/pred/fives_val), no model run",
    )
    json.dump(head, open(os.path.join(out, "head_check.json"), "w"), indent=1, default=str)
    print(
        "head check:",
        head["recorded"].get("junction_two_bins_share"),
        head["rerun_on_validation"].get("junction_two_bins_share"),
    )

    paths = [
        "tangentnet/targets",
        "scripts/make_targets.py",
        "tangentnet/preprocess",
        "tangentnet/vessels.py",
    ]
    td = {}
    for t0 in ("final-code-v1", "final-code-v2"):
        r = sh(["git", "diff", "--stat", f"{t0}", "final-v1", "--", *paths])
        td[f"{t0}..final-v1"] = r.stdout.strip() or "no changes"
    td["targets_code_files"] = sh(
        ["git", "ls-tree", "-r", "--name-only", "final-v1", "--", *paths]
    ).stdout.split()
    r = sh(
        [
            sys.executable,
            "scripts/target_agreement.py",
            "classes",
            "--cache",
            os.path.join(CACHE, "fives"),
            "--split",
            os.path.join(ROOT, "configs", "split_fives.json"),
            "--out",
            os.path.join(out, "target_classes.json"),
        ]
    )
    td["target_classes_rerun_rc"] = r.returncode
    old = os.path.join(RES, "target_classes.json")
    if os.path.exists(old) and os.path.exists(os.path.join(out, "target_classes.json")):
        td["target_classes_identical_to_saved"] = json.load(open(old)) == json.load(
            open(os.path.join(out, "target_classes.json"))
        )
    from make_targets import targets_fields

    rng = np.random.default_rng(0)
    ids = sorted(rng.choice(split["train"], 20, replace=False).tolist())
    reg = []
    for rid in ids:
        rec = load_record(os.path.join(CACHE, "fives"), rid)
        t = targets_fields((rec["gt"] > 0).astype(np.uint8), (rec["fov"] > 0).astype(np.uint8))
        row = dict(id=rid)
        for k in ("vessel", "skeleton", "junction_disc", "radius", "angles", "w_o", "w_r"):
            A, B = np.asarray(t[k]), np.asarray(rec[k])
            if A.shape != B.shape:
                row[k] = "shape differs"
                continue
            row[k] = bool(
                np.array_equal(np.nan_to_num(A.astype(np.float32)), np.nan_to_num(B.astype(np.float32)))
            )
        row["n_junctions_cached"] = len(rec["junctions"])
        row["n_junctions_now"] = len(t["junctions"])
        reg.append(row)
    pd.DataFrame(reg).to_csv(os.path.join(out, "targets_regenerated_vs_cache.csv"), index=False)
    td["training_targets_cache_written"] = ist(
        os.path.getmtime(os.path.join(CACHE, "fives", f"{split['train'][0]}.npz"))
    )
    td["regenerated_identical_images"] = int(
        sum(
            all(
                v is True
                for k, v in r.items()
                if k in ("vessel", "skeleton", "junction_disc", "radius", "angles", "w_o", "w_r")
            )
            for r in reg
        )
    )
    td["regenerated_n"] = len(reg)
    json.dump(td, open(os.path.join(out, "targets.json"), "w"), indent=1)
    print("targets:", {k: v for k, v in td.items() if k != "targets_code_files"})

    # A2 tests
    r = sh([sys.executable, "-m", "pytest", "tests", "--collect-only", "-q"])
    open(os.path.join(out, "tests_list.txt"), "w").write(r.stdout)
    r = sh([sys.executable, "-m", "pytest", "tests", "-q", "-rA"], timeout=3600)
    open(os.path.join(out, "tests_run.txt"), "w").write(r.stdout + r.stderr)
    print("pytest:", r.stdout.strip().splitlines()[-1] if r.stdout.strip() else r.returncode)

    # A2 tag timing next to the first training
    tags = sh(
        ["git", "tag", "-l", "--format=%(refname:short)|%(creatordate:iso)|%(objectname:short)"]
    ).stdout.split("\n")
    rows = [dict(item=t.split("|")[0], time=t.split("|")[1], commit=t.split("|")[2]) for t in tags if t]
    qlog = os.path.join(ROOT, "run_queue.log")  # training queue log (server copy only)
    if os.path.exists(qlog):
        first = open(qlog).readline().strip()
        b1cfg = os.path.join(RUNS, "b1_s0", "config.json")
        rows.append(
            dict(
                item="first training started (run_queue.log line 1, b1_s0)",
                time=datetime.fromtimestamp(os.path.getmtime(b1cfg), IST).strftime("%Y-%m-%d ")
                + first[:8]
                + " +0530",
                commit="",
            )
        )
    remotes = sh(["git", "remote", "-v"]).stdout.strip()
    tt = pd.DataFrame(rows).sort_values("time")
    tt.to_csv(os.path.join(out, "tag_timing.csv"), index=False)
    open(os.path.join(out, "git_remotes.txt"), "w").write(
        remotes or "no git remote configured: no tag was ever pushed\n"
    )
    print(tt.to_string(index=False))


def coverage(a):
    out = d("checks")
    data = load_data()
    rows = []
    for m in ALL_MODELS:
        r = {"Model": NAME.get(m, m.upper())}
        for c in COHORTS:
            n = len(data.get(m, {}).get(c, {}))
            r[COHORT_NAME[c]] = f"{n} seed{'s' if n > 1 else ''}" if n else "not run"
        rows.append(r)
    write(
        pd.DataFrame(rows),
        out,
        "coverage",
        "Coverage: model × cohort",
        "Seeds with a saved per-image result for each cohort; 'not run' combinations are reported as such and not run "
        "now (A4 and the ablations were only planned on FIVES test, synthetic and the stress cohort; B7, A11 and B8 "
        "on the cohorts their stage listed).",
        highlight=None,
    )
    pm = []
    for rd in sorted(glob.glob(os.path.join(RUNS, "*_s*", "pred", "*"))):
        fs = sorted(glob.glob(os.path.join(rd, "*.npz")))
        if not fs:
            continue
        z = np.load(fs[0])
        p = z["prob"]
        pm.append(
            dict(
                run=rd.split(os.sep)[-3],
                cohort=os.path.basename(rd),
                files=len(fs),
                dtype=str(p.dtype),
                distinct_values_first_file=int(len(np.unique(p))),
                is_probability=bool(len(np.unique(p)) > 2),
                arrays=",".join(z.files),
            )
        )
    pm = pd.DataFrame(pm)
    pm.to_csv(os.path.join(out, "probability_maps.csv"), index=False)
    print(pd.DataFrame(rows).to_string(index=False))
    print("probability maps saved for", int(pm["is_probability"].sum()), "of", len(pm), "run/cohort folders")


def per_image_lesions(raw_csv, model, typ, rmin=None, ids=None):
    """(n_images, n_seeds) of the mean per-lesion FP per image, stress cohort."""
    lf = pd.read_csv(raw_csv)
    lf = lf[(lf["model"] == model) & (lf["type"] == typ) & lf["fp"].notna()]
    if rmin is not None:
        lf = lf[lf["eq_radius"] >= rmin]
    if lf.empty:
        return None, None
    t = lf.groupby(["id", "seed"])["fp"].mean().unstack("seed")
    if ids is not None:
        t = t.reindex(ids)
    return t.to_numpy(float), t.index.tolist()


def lesion_raw():
    f = os.path.join(RES, os.environ.get("TN_PAPER_DIR", "paper"), "raw", "stress_lesion_fp.csv")
    if not os.path.exists(f):
        sys.exit("run scripts/paper.py first (it writes raw/stress_lesion_fp.csv)")
    return f


def mat(data, m, cohort, metric, ids=None, lesion=None):
    """(n, seeds) matrix and ids for a model."""
    if metric in ("haem_fp", "ma_fp", "haem_fp_r8"):
        typ = "haemorrhage" if metric.startswith("haem") else "microaneurysm"
        return per_image_lesions(lesion, m, typ, 8 if metric == "haem_fp_r8" else None, ids)
    if cohort not in data.get(m, {}):
        return None, None
    ref = next(iter(data[m][cohort].values()))
    ids = ids if ids is not None else ref["id"].tolist()
    M = matrix(data[m][cohort], metric, ids)
    return M, ids


def pair(data, a, b, cohort, metric, ids=None, lesion=None, kind=AFTER, cls=None):
    if metric in ("haem_fp", "ma_fp", "haem_fp_r8"):
        cohort = "stress"
    A, ia = mat(data, a, cohort, metric, ids, lesion)
    if A is None:
        return None
    B, _ = mat(data, b, cohort, metric, ia, lesion)
    if B is None:
        return None
    r = bootstrap_diff(A, B, 10000, seed=0)
    small = r["n"] < 30
    single = min(A.shape[1], B.shape[1]) == 1
    return {
        "Comparison": f"{SHORT[a]} − {SHORT[b]}",
        "Cohort": COHORT_NAME.get(cohort, cohort) + (f", {cls}" if cls else ""),
        "Metric": lb(metric),
        "n": r["n"],
        "Seeds": f"{A.shape[1]} vs {B.shape[1]}",
        f"{SHORT[a]}": fmt(np.nanmean(A, 0), metric),
        f"{SHORT[b]}": fmt(np.nanmean(B, 0), metric),
        "Difference": dfmt(r["diff"], metric),
        "95% interval": f"[{dfmt(r['lo'], metric)}, {dfmt(r['hi'], metric)}]",
        "p (unadjusted)": "—" if (small or single) else f"{r['p']:.4f}",
        "Type": kind
        + (", interval only (n < 30)" if small else ", interval only (single seed)" if single else ""),
        "_diff": r["diff"],
        "_lo": r["lo"],
        "_hi": r["hi"],
    }


def tidy(rows):
    df = pd.DataFrame([r for r in rows if r])
    if df.empty:
        return df
    out = []
    for _, r in df.iterrows():
        a, b = r["Comparison"].split(" − ")
        out.append(
            {
                "Comparison": r["Comparison"],
                "Cohort": r["Cohort"],
                "Metric": r["Metric"],
                "n": r["n"],
                "Seeds": r["Seeds"],
                "First model": r.get(a, "—"),
                "Second model": r.get(b, "—"),
                "Difference": r["Difference"],
                "95% interval": r["95% interval"],
                "p (unadjusted)": r["p (unadjusted)"],
                "Type": r["Type"],
            }
        )
    return pd.DataFrame(out)


def effect(lo, hi):
    return "lower" if hi < 0 else "higher" if lo > 0 else "no difference"


def seeds_vs_single(data, out, boot):
    single = dict(data)
    for m in EXTRA + ["a2"]:
        single[m] = {c: {s: df for s, df in per.items() if s == 0} for c, per in data.get(m, {}).items()}
    mets = [
        ("fives_test", m)
        for m in (
            "F1",
            "clDice",
            "betti0_err",
            "betti1_err",
            "extension_px",
            "crossing_recall",
            "end_recall_0_4",
        )
    ]
    mets += [("synthetic_test", "crossing_recall"), ("stress", "lesion_fp_rate")]
    rows = []
    for x in EXTRA + ["a2"]:
        for c, met in mets:
            o, n = pair(single, "a5", x, c, met), pair(data, "a5", x, c, met)
            if not o or not n:
                continue
            eo, en = effect(o["_lo"], o["_hi"]), effect(n["_lo"], n["_hi"])
            status = (
                "same"
                if eo == en
                else "disappears"
                if en == "no difference"
                else "appears"
                if eo == "no difference"
                else "flips"
            )
            rows.append(
                {
                    "Comparison": f"A5 − {SHORT[x]}",
                    "Cohort": COHORT_NAME.get(c, c),
                    "Metric": lb(met),
                    f"{SHORT[x]} seed 0": o.get(SHORT[x], "—"),
                    f"{SHORT[x]} 3 seeds": n.get(SHORT[x], "—"),
                    "A5 (3 seeds)": n.get("A5", "—"),
                    "Difference, X seed 0": o["Difference"],
                    "95% interval, X seed 0": o["95% interval"],
                    "Difference, X 3 seeds": n["Difference"],
                    "95% interval, X 3 seeds": n["95% interval"],
                    "A5 vs X, before": eo,
                    "A5 vs X, now": en,
                    "Change": status,
                }
            )
    tab = []
    for r in rows:
        x = r["Comparison"].split(" − ")[1]
        tab.append({("X" + k[len(x) :] if k.startswith(x + " ") else k): v for k, v in r.items()})
    write(
        pd.DataFrame(tab),
        out,
        "C17_single_vs_three_seeds",
        "C17: A5 − X with X at seed 0 only (as reported before) and with X's three seeds (DECISIONS 25)",
        boot
        + " A5 always has its three seeds. 'lower'/'higher' = A5's value is lower/higher than X's with the 95% "
        "interval excluding 0; 'no difference' = the interval contains 0. Change: same, disappears (an effect seen "
        "with one seed is no longer there), appears, or flips (opposite sign). " + AFTER + ". " + SEC,
        highlight=None,
    )
    return pd.DataFrame(tab)


def stats(a):
    out = d("stats")
    data = load_data()
    les = lesion_raw()
    nd = json.load(open(os.path.join(RES, "near_duplicates.json")))
    BOOT = (
        "Paired bootstrap over images (10,000 resamples, seed 0; each model's seeds resampled separately, a single-"
        "seed model keeps its one seed). Interval = 2.5th–97.5th percentile of the resampled differences."
    )

    # 7. the four main comparisons, rechecked
    prim = []
    for x, y, m in PRIMARY:
        A, ids = mat(data, x, "fives_test", m)
        B, _ = mat(data, y, "fives_test", m, ids)
        prim.append(dict(model=x, vs=y, metric=m, **bootstrap_diff(A, B, 10000, seed=0)))
    sig, adj = holm([p["p"] for p in prim])
    old = pd.read_csv(os.path.join(RES, "stats", "primary.csv"))
    rows = []
    for p, s, q in zip(prim, sig, adj):
        o = old[(old["model"] == p["model"]) & (old["vs"] == p["vs"]) & (old["metric"] == p["metric"])].iloc[
            0
        ]
        rows.append(
            {
                "Comparison": f"{SHORT[p['model']]} − {SHORT[p['vs']]}",
                "Metric": lb(p["metric"]),
                "n": p["n"],
                "Difference": dfmt(p["diff"], p["metric"]),
                "95% interval": f"[{dfmt(p['lo'], p['metric'])}, {dfmt(p['hi'], p['metric'])}]",
                "p": f"{p['p']:.4f}",
                "Holm p": f"{q:.4f}" + (" †" if s else ""),
                "Frozen stats/primary.csv Holm p": f"{o['p_holm']:.4f}",
                "Identical": "yes"
                if abs(o["diff"] - p["diff"]) < 1e-12
                and abs(o["lo"] - p["lo"]) < 1e-12
                and abs(o["p_holm"] - q) < 1e-12
                else "NO",
            }
        )
    write(
        pd.DataFrame(rows),
        out,
        "C07_primary_recheck",
        "C7: the four main comparisons, rechecked (FIVES test, n = 200)",
        BOOT + " Holm over the four. † significant at 0.05.",
        highlight=None,
    )

    # 8. A5 vs B2, exploratory
    fives_m = [
        "F1",
        "clDice",
        "betti0_err",
        "betti1_err",
        "extension_px",
        "crossing_recall",
        "end_recall_0_4",
    ]
    r8 = [pair(data, "a5", "b2", "fives_test", m) for m in fives_m]
    r8 += [pair(data, "a5", "b2", "stress", m, lesion=les) for m in ("haem_fp", "ma_fp")]
    for c in ("stare", "chase_db1"):
        r8 += [pair(data, "a5", "b2", c, m) for m in ("betti0_err", "extension_px")]
    for m in fives_m:
        r8.append(pair(data, "a5", "b2", "hrf", m))
    r8.append(pair(data, "a5", "b2", "idrid", "lesion_fp_rate"))
    write(
        tidy(r8),
        out,
        "C08_a5_vs_b2",
        "C8: A5 − B2, all exploratory (B2 added after the test pass)",
        BOOT
        + " Haemorrhage and microaneurysm FP are per-lesion rates averaged per image on the lesion stress cohort "
        "(haemorrhages eroded 2 px, microaneurysms not eroded). STARE and CHASE_DB1: intervals only (n < 30). "
        "Negative difference = A5 lower.",
        highlight=None,
    )

    # 9. other exploratory comparisons
    r9 = [
        pair(data, "b2", "b3", "fives_test", "extension_px"),
        pair(data, "b1", "b3", "fives_test", "extension_px"),
    ]
    r9 += [pair(data, "a5", "b8", "fives_test", m) for m in ("betti0_err", "clDice", "extension_px")]
    for abl in ("a2", "a4", "a6", "a7", "a11", "b7"):
        r9 += [pair(data, "a5", abl, "fives_test", m) for m in ("F1", "clDice", "betti0_err", "extension_px")]
    t9 = tidy(r9)
    t9.loc[t9["Comparison"].str.contains("A2|A4|A6|A7|A11|B7"), "p (unadjusted)"] = "—"
    t9.loc[t9["Comparison"].str.contains("A2|A4|A6|A7|A11|B7"), "Type"] = AFTER + ", ablation: interval only"
    write(
        t9,
        out,
        "C09_other_comparisons",
        "C9: other exploratory comparisons, FIVES test (n = 200)",
        BOOT + " Ablations against A5: intervals only. A2, A4, A6, A7, A11 and B7 three seeds. " + SEC,
        highlight=None,
    )

    # 10. per disease class
    ref = next(iter(data["a5"]["fives_test"].values()))
    rows, rowsd = [], []
    for cls in sorted(ref["cls"].unique()):
        ids = ref.loc[ref["cls"] == cls, "id"].tolist()
        for m in MAIN5:
            r = {"Class": cls, "Model": NAME[m], "n": len(ids)}
            for met in ("betti0_err", "extension_px"):
                M, _ = mat(data, m, "fives_test", met, ids)
                ci = bootstrap_ci_single(M, 10000, seed=0)
                r[lb(met)] = fmt(np.nanmean(M, 0), met)
                r[f"{LBL[met]} 95% interval"] = (
                    f"[{ci['lo']:.{1 if met == 'extension_px' else 3}f}, "
                    f"{ci['hi']:.{1 if met == 'extension_px' else 3}f}]"
                )
            rows.append(r)
            if m != "a5":
                for met in ("betti0_err", "extension_px"):
                    rowsd.append(pair(data, "a5", m, "fives_test", met, ids=ids, cls=cls))
    write(
        pd.DataFrame(rows),
        out,
        "C10a_per_class",
        "C10: per disease class, FIVES test (50 images each)",
        "Mean ± s.d. over seeds; interval = bootstrap of the model's mean over images and seeds (10,000 resamples, "
        "seed 0). " + AFTER + " for B2.",
    )
    write(
        tidy(rowsd),
        out,
        "C10b_per_class_differences",
        "C10: A5 − each model per disease class (50 images each)",
        BOOT,
        highlight=None,
    )

    # 11. extension split by observer 2 (STARE, CHASE_DB1)
    rows, rd11 = [], []
    for c in ("stare", "chase_db1"):
        for m in MAIN5:
            if c not in data.get(m, {}):
                rows.append({"Cohort": COHORT_NAME[c], "Model": NAME[m], "Seeds": "not run"})
                continue
            E = [df["extension_px"].mean() for df in data[m][c].values()]
            E2 = [df["ext_obs2_px"].mean() for df in data[m][c].values()]
            E0 = [df["ext_none_px"].mean() for df in data[m][c].values()]
            sh_ = [
                df["ext_obs2_px"].sum() / max(df["extension_px"].sum(), 1e-9) for df in data[m][c].values()
            ]
            rows.append(
                {
                    "Cohort": COHORT_NAME[c],
                    "Model": NAME[m],
                    "Seeds": len(E),
                    "Extension (px) ↓": fmt(E, "extension_px"),
                    "on observer 2's vessels (px)": fmt(E2, "extension_px"),
                    "on neither observer (px) ↓": fmt(E0, "extension_px"),
                    "share on observer 2": fmt(sh_, digits=3),
                }
            )
            if m != "a5":
                rd11 += [pair(data, "a5", m, c, met) for met in ("ext_obs2_px", "ext_none_px")]
    write(
        pd.DataFrame(rows),
        out,
        "C11a_observer2_extension",
        "C11: extension length split by observer 2 (STARE n = 20, CHASE_DB1 n = 28)",
        "Extension = predicted centreline outside observer 1's vessels (dilated 3 px) and connected to them; split into "
        "the part that falls on observer 2's vessels (dilated 3 px: vessels observer 1 did not draw) and the part on "
        "neither observer. Share = summed observer-2 extension / summed extension, per seed. Mean ± s.d. over seeds.",
    )
    write(
        tidy(rd11),
        out,
        "C11b_observer2_extension_differences",
        "C11: A5 − each model, extension split by observer 2",
        BOOT + " Intervals only (n < 30).",
        highlight=None,
    )

    # F1 against both observers incl. B2 (from saved predictions)
    obs2_f1(data, out)

    # 12. near-duplicates
    pairs = pd.DataFrame(nd["pairs"]).rename(
        columns={
            "test": "Test image",
            "train": "Matched train/validation image",
            "hamming": "pHash distance (64 bit)",
        }
    )
    write(
        pairs,
        d("supplementary"),
        "S_near_duplicate_pairs",
        f"Near-duplicate pairs ({nd['count']} FIVES test images)",
        "For each FIVES test image, the closest training or validation image by 64-bit perceptual hash; listed when the "
        "Hamming distance is ≤ 4 (scripts/near_duplicates.py).",
        highlight=None,
    )
    keep = [i for i in ref["id"] if i not in set(nd["exclude_test_ids"])]
    rows = []
    for m in TABLE1:
        r = {"Model": NAME[m], "Seeds": len(data.get(m, {}).get("fives_test", {}))}
        for met in ("F1", "clDice", "betti0_err", "betti1_err", "extension_px"):
            M, _ = mat(data, m, "fives_test", met, keep)
            r[lb(met)] = fmt(np.nanmean(M, 0), met) if M is not None else "—"
        rows.append(r)
    prim2 = []
    for x, y, m in PRIMARY:
        A, _ = mat(data, x, "fives_test", m, keep)
        B, _ = mat(data, y, "fives_test", m, keep)
        prim2.append(dict(model=x, vs=y, metric=m, **bootstrap_diff(A, B, 10000, seed=0)))
    sig, adj = holm([p["p"] for p in prim2])
    notes = [
        "Main comparisons on the 155 images (Holm over four; † significant at 0.05): "
        + "; ".join(
            f"{SHORT[p['model']]} − {SHORT[p['vs']]} {lb(p['metric'])}: {dfmt(p['diff'], p['metric'])} "
            f"[{dfmt(p['lo'], p['metric'])}, {dfmt(p['hi'], p['metric'])}], "
            f"Holm p = {q:.4f}{' †' if s else ''}"
            for p, q, s in zip(prim2, adj, sig)
        )
    ]
    write(
        pd.DataFrame(rows),
        out,
        "C12_near_duplicates_removed",
        f"C12: Table I without the {nd['count']} near-duplicate test images (n = {len(keep)})",
        "Mean ± s.d. over seeds. " + AFTER + ".",
        notes,
    )
    pd.DataFrame(
        [
            dict(
                model=p["model"],
                vs=p["vs"],
                metric=p["metric"],
                diff=p["diff"],
                lo=p["lo"],
                hi=p["hi"],
                p=p["p"],
                p_holm=q,
                holm_significant=bool(s),
                n=p["n"],
            )
            for p, q, s in zip(prim2, adj, sig)
        ]
    ).to_csv(os.path.join(out, "C12_primary_without_near_duplicates.csv"), index=False)

    # 14. breakdowns for all reported models incl. B2
    rows = []
    for m in TABLE1 + ["a2", "a4", "a6", "a7"]:
        cb = crossing_bins(m, "synthetic_test")
        if not cb:
            continue
        r = {"Model": NAME[m], "Seeds": len(cb.get("<20°", []))}
        for k in ("<20°", "20–45°", ">45°"):
            r[f"synthetic crossings {k} ↑"] = (
                fmt(cb.get(k, [])) + f" (n {int(np.mean(cb.get('n ' + k, [0])))})"
            )
        for met in ("end_recall_0_4", "end_recall_4_8", "end_recall_8_16", "end_recall_far32"):
            v = [df[met].mean() for df in data.get(m, {}).get("fives_test", {}).values() if met in df]
            r[lb(met)] = fmt(v)
        rows.append(r)
    write(
        pd.DataFrame(rows),
        out,
        "C14a_crossings_and_ends",
        "C14: crossing recall by angle (synthetic, n = 50) and recall near vessel ends (FIVES test)",
        "Crossings binned by the angle between the two vessels (synthetic, exact geometry); n = crossings per seed. "
        "Recall of the true centreline by distance from true vessel ends. Mean ± s.d. over seeds.",
    )
    r14 = [
        pair(data, "a5", "a7", "stress", "haem_fp_r8", lesion=les),
        pair(data, "a5", "b2", "stress", "haem_fp_r8", lesion=les),
        pair(data, "a5", "b1", "stress", "haem_fp_r8", lesion=les),
    ]
    write(
        tidy(r14),
        out,
        "C14b_haemorrhage_r8",
        "C14: haemorrhage FP, equivalent radius ≥ 8 px (lesion stress cohort)",
        BOOT + " " + SEC,
        highlight=None,
    )

    seeds_vs_single(data, out, BOOT)

    # 15. vascular measurement agreement incl. B2
    cl = d("clinical")
    r = sh([sys.executable, "scripts/clinical.py", "--models", ",".join(MAIN5), "--out", cl], timeout=7200)
    if r.returncode:
        print(r.stdout[-2000:], r.stderr[-2000:])
    else:
        clinical_table(cl, out)

    print("stats written to", out)


def obs2_f1(data, out):
    rows = []
    for cohort in ("stare", "chase_db1"):
        recs = {
            r["id"]: load_record(os.path.join(CACHE, cohort), r["id"])
            for r in load_index(os.path.join(CACHE, cohort))
        }
        from tangentnet.metrics import conventional

        for m in MAIN5:
            for run in runs_of(m):
                for rid, rec in recs.items():
                    pf = os.path.join(RUNS, run, "pred", cohort, f"{rid}.npz")
                    if not os.path.exists(pf) or rec.get("gt2") is None:
                        continue
                    pred = np.load(pf)["prob"].astype(np.float32) >= thr_of(run)
                    fov = rec["fov"] > 0
                    rows.append(
                        dict(
                            cohort=cohort,
                            model=m,
                            seed=int(run.rsplit("_s", 1)[1]),
                            id=rid,
                            F1_obs1=conventional(pred, None, rec["gt"] > 0, fov)["F1"],
                            F1_obs2=conventional(pred, None, rec["gt2"] > 0, fov)["F1"],
                        )
                    )
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(out, "f1_both_observers_per_image.csv"), index=False)
    t = []
    for (c, m), g in df.groupby(["cohort", "model"]):
        s = g.groupby("seed")[["F1_obs1", "F1_obs2"]].mean()
        t.append(
            {
                "Cohort": COHORT_NAME[c],
                "Model": NAME[m],
                "Seeds": len(s),
                "F1 vs observer 1 (%) ↑": fmt(s["F1_obs1"], "F1"),
                "F1 vs observer 2 (%) ↑": fmt(s["F1_obs2"], "F1"),
            }
        )
    write(
        pd.DataFrame(t),
        out,
        "C11c_f1_both_observers",
        "F1 against observer 1 and observer 2 (STARE, CHASE_DB1)",
        "From the saved predictions at each model's frozen threshold. Mean ± s.d. over seeds.",
    )


def clinical_table(cl, out):
    pi = pd.read_csv(os.path.join(cl, "per_image.csv"))
    rows = []
    for m in MAIN5:
        g = pi[pi["model"] == m]
        if g.empty:
            continue
        r = {"Model": NAME[m], "Seeds": g["seed"].nunique()}
        for q, nm in (("density", "vessel density"), ("branches", "branch count")):
            per = []
            for s, gs in g.groupby("seed"):
                x, y = gs[f"{q}_pred"].to_numpy(float), gs[f"{q}_gt"].to_numpy(float)
                per.append((icc_2_1(x, y), np.mean(np.abs(x - y)), np.mean(x - y)))
            per = np.array(per)
            dg = 4 if q == "density" else 1
            r[f"{nm} ICC ↑"] = fmt(per[:, 0])
            r[f"{nm} MAE ↓"] = fmt(per[:, 1], digits=dg)
            r[f"{nm} bias"] = fmt(per[:, 2], digits=dg)
        rows.append(r)
    write(
        pd.DataFrame(rows),
        out,
        "C15_vascular_agreement",
        "C15: vessel density and branch count against the reference, FIVES test (n = 200)",
        "ICC(2,1) (absolute agreement), mean absolute error and mean bias (prediction − reference) per seed, then mean ± "
        "s.d. over seeds. Density = vessel pixels / FOV pixels; branch count from the skeleton graph (scripts/clinical.py).",
    )


THRS = np.round(np.arange(0.30, 0.9001, 0.05), 2)


def _sweep_one(args):
    model, run, rid, b1run = args
    import cv2
    import torch

    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    from evaluate import load_gtc
    from tangentnet.metrics import betti_errors, extension
    from skimage.morphology import skeletonize

    gtc = load_gtc(os.path.join(CACHE, "fives"), rid)
    src = b1run if model == "b8" else run
    prob = np.load(os.path.join(RUNS, src, "pred", "fives_test", f"{rid}.npz"))["prob"].astype(np.float32)
    out = []
    if model == "b8":
        from b8_gap_closing import close_gaps
    for t in THRS:
        p = close_gaps(prob, float(t), gtc["fov"])[0] if model == "b8" else prob
        pred = (p >= np.float32(t)) & gtc["fov"]
        b = betti_errors(pred, gtc)
        e = extension(skeletonize(pred & gtc["region"]), gtc["gt_dil"], gtc["region"])
        out.append(
            dict(
                model=model,
                run=run,
                seed=int(run.rsplit("_s", 1)[1]),
                id=rid,
                threshold=float(t),
                betti0_err=b["betti0_err"],
                extension_px=e["extension_px"],
            )
        )
    return out


def sweep(a):
    out = d("sweep")
    f = os.path.join(out, "sweep_per_image.csv")
    ids = sorted(r["id"] for r in load_index(os.path.join(CACHE, "fives")) if r["id"].startswith("test_"))
    redo = [m for m in a.redo.split(",") if m]
    keep_rows = None
    if os.path.exists(f) and redo:
        old = pd.read_csv(f)
        keep_rows = old[~old["model"].isin(redo)]
    if not os.path.exists(f) or redo:
        jobs = []
        for m in redo or MAIN5:
            for run in runs_of(m):
                b1run = run.replace("b8", "b1")
                jobs += [(m, run, rid, b1run) for rid in ids]
        rows = []
        t0 = time.time()
        with Pool(a.workers) as p:
            for i, r in enumerate(p.imap_unordered(_sweep_one, jobs, chunksize=4)):
                rows += r
                if i % 500 == 0:
                    print(f"sweep {i}/{len(jobs)} {time.time() - t0:.0f}s", flush=True)
        new = pd.DataFrame(rows)
        (pd.concat([keep_rows, new]) if keep_rows is not None else new).to_csv(f, index=False)
    df = pd.read_csv(f)
    seedm = df.groupby(["model", "seed", "threshold"])[["betti0_err", "extension_px"]].mean().reset_index()
    rows = []
    for (m, t), g in seedm.groupby(["model", "threshold"]):
        rows.append(
            {
                "Model": NAME[m],
                "Threshold": f"{t:.2f}",
                "Seeds": len(g),
                "Betti-0 error ↓": fmt(g["betti0_err"]),
                "Extension length (px) ↓": fmt(g["extension_px"], "extension_px"),
                "_m": m,
                "_t": t,
                "_b": g["betti0_err"].mean(),
                "_e": g["extension_px"].mean(),
            }
        )
    tab = pd.DataFrame(rows)
    order = {m: i for i, m in enumerate(MAIN5)}
    tab = tab.sort_values(["_t", "_m"], key=lambda s: s.map(order) if s.name == "_m" else s)
    write(
        tab[[c for c in tab.columns if not c.startswith("_")]],
        out,
        "C13_threshold_sweep",
        "C13: threshold sweep, FIVES test (n = 200), " + AFTER,
        "Betti-0 error and extension length recomputed from the saved test probability maps at fixed thresholds "
        "0.30–0.90 (the plan asked 0.30–0.70; extended because B2's and B3's frozen thresholds are 0.69–0.82). B8 = B1's "
        "probability maps + gap closing run at each threshold. Mean ± s.d. over seeds.",
        highlight=None,
    )
    # ordering at each threshold
    rk = []
    for t, g in tab.groupby("_t"):
        rk.append(
            {
                "Threshold": f"{t:.2f}",
                "Betti-0 order (best first)": " < ".join(SHORT[m] for m in g.sort_values("_b")["_m"]),
                "Extension order (best first)": " < ".join(SHORT[m] for m in g.sort_values("_e")["_m"]),
                "A5 better than B1 on both": "yes"
                if (
                    g.set_index("_m").loc["a5", "_b"] < g.set_index("_m").loc["b1", "_b"]
                    and g.set_index("_m").loc["a5", "_e"] < g.set_index("_m").loc["b1", "_e"]
                )
                else "no",
                "A5 better than B2 on both": "yes"
                if (
                    g.set_index("_m").loc["a5", "_b"] < g.set_index("_m").loc["b2", "_b"]
                    and g.set_index("_m").loc["a5", "_e"] < g.set_index("_m").loc["b2", "_e"]
                )
                else "no",
            }
        )
    frozen = {m: [thr_of(r) for r in runs_of(m if m != "b8" else "b1")] for m in MAIN5}
    write(
        pd.DataFrame(rk),
        out,
        "C13_ordering",
        "C13: model order at each threshold (" + AFTER + ")",
        "Frozen thresholds (seeds 0/1/2): "
        + "; ".join(f"{SHORT[m]} {', '.join(f'{t:.2f}' for t in v)}" for m, v in frozen.items()),
        highlight=None,
    )
    plot_sweep(tab, frozen, out)


def plot_sweep(tab, frozen, out):
    plt = setup_mpl()
    col = dict(b1=OI["black"], b2=OI["purple"], b3=OI["orange"], b8=OI["sky"], a5=OI["vermillion"])
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.8))
    for m, g in tab.groupby("_m"):
        g = g.sort_values("_t")
        for ax, k in zip(axs, ("_b", "_e")):
            ax.plot(g["_t"], g[k], "-o", ms=2.5, color=col[m], lw=1.2 if m == "a5" else 0.9, label=SHORT[m])
            for ft in frozen[m]:
                ax.plot(
                    [ft],
                    [np.interp(ft, g["_t"], g[k])],
                    marker="*",
                    ms=7,
                    color=col[m],
                    mec="k",
                    mew=0.3,
                    ls="none",
                )
    for ax, t in zip(axs, ("Betti-0 error ↓", "extension length (px) ↓")):
        ax.set_xlabel("threshold")
        ax.set_ylabel(t)
        ax.axvspan(0.30, 0.70, color="#f0f0f0", zorder=0, lw=0)
    axs[0].legend(fontsize=6.5, frameon=False, ncol=2)
    fig.text(
        0.0,
        -0.06,
        "FIVES test (n = 200), " + AFTER + ". Stars: each seed's frozen threshold. Shaded: the plan's "
        "0.30–0.70 range. Mean over seeds.",
        fontsize=6.5,
    )
    fig.tight_layout()
    savefig(fig, out, "C13_threshold_sweep")
    plt.close(fig)


def figures(a):
    out = d("main")
    data = load_data()
    les = lesion_raw()
    primary = pd.read_csv(os.path.join(RES, "stats", "primary.csv"))
    # 17. Table I
    rows = []
    for m in TABLE1:
        r = {"Model": NAME[m], "Seeds": len(data[m]["fives_test"])}
        for met in ("F1", "clDice", "betti0_err", "betti1_err", "extension_px"):
            v = np.array([df[met].mean() for df in data[m]["fives_test"].values()])
            cell, key = fmt(v, met), lb(met).replace("extension length (px)", "Extension (px)")
            sig = primary[
                (primary.model == m) & (primary.metric == met) & primary.holm_significant.astype(bool)
            ]
            r[key] = cell + (" †" if len(sig) else "")
        rows.append(r)
    marks = "; ".join(
        f"{SHORT[p.model]} − {SHORT[p.vs]} {lb(p.metric)}: {dfmt(p['diff'], p.metric)}, Holm p = {p.p_holm:.4f}"
        f"{' †' if p.holm_significant else ''}"
        for _, p in primary.iterrows()
    )
    write(
        pd.DataFrame(rows),
        out,
        "table_I_fives",
        "Table I: FIVES test (n = 200)",
        "Mean ± s.d. over seeds of per-seed means; F1 and clDice in per cent; thresholds fixed on validation. "
        "† significant main comparison against B1 (Holm over four, p < 0.05). ‡ B2 added after the test pass. "
        + SEC,
        [
            "Main comparisons only (Holm over four; † significant at 0.05): " + marks + ".",
            "B7 = FR-UNet with our recipe; B8 = B1 + orientation-aware gap closing (settings fixed in advance); A11 = A5 + Skeleton Recall.",
        ],
    )
    # 18. Table II
    xb = {}
    for m in MAIN5:
        cb = crossing_bins(m, "synthetic_test")
        xb[m] = cb
    rows, rows_nohrf = [], []
    for m in MAIN5:
        r = {"Model": NAME[m], "Seeds": len(data[m]["fives_test"])}
        for c in ("chase_db1", "stare", "hrf"):
            mets = (
                (("betti0_err", "Betti-0 ↓"), ("ext_none_px", "growth on neither obs. (px) ↓"))
                if c != "hrf"
                else (("betti0_err", "Betti-0 ↓"), ("extension_px", "ext. (px) ↓"))
            )
            for met, nm in mets:
                v = [df[met].mean() for df in data.get(m, {}).get(c, {}).values()]
                r[f"{COHORT_NAME[c]} {nm}"] = (
                    fmt(v, "extension_px" if met.endswith("_px") else met) if v else "not run"
                )
        r["Crossing recall ↑"] = fmt([df["crossing_recall"].mean() for df in data[m]["fives_test"].values()])
        r["End recall 0–4 px ↑"] = fmt([df["end_recall_0_4"].mean() for df in data[m]["fives_test"].values()])
        H, _ = per_image_lesions(les, m, "haemorrhage")
        r["Haem. FP* ↓"] = fmt(np.nanmean(H, 0)) if H is not None else "—"
        v = [df["lesion_fp_rate"].mean() for df in data.get(m, {}).get("idrid", {}).values()]
        r["IDRiD FP ↓"] = fmt(v) if v else "not run"
        rows.append(r)
        rows_nohrf.append({k: v for k, v in r.items() if not k.startswith("HRF")})
    cap = (
        "Zero-shot cohorts (CHASE_DB1 n = 28 and STARE n = 20, scored against observer 1; HRF n = 45): Betti-0 error "
        "and growth on neither observer (predicted centreline outside both observers' vessels, connected to them; "
        "report Table 6); HRF has one observer, so its column is extension length. Crossing and end recall on FIVES "
        "test (n = 200). *Haemorrhage FP on the lesion stress cohort (50 images, 178 haemorrhages): share of each "
        "haemorrhage's pixels (eroded 2 px, true vessel excluded) predicted as vessel, averaged per image, then over "
        "images (image-weighted, the unit of the bootstrap intervals; DECISIONS 27). IDRiD FP: share of lesion pixels "
        "predicted as vessel (n = 81). Mean ± s.d. over seeds; thresholds fixed on validation. ‡ B2 added after the "
        "test pass (evaluated once on every cohort here)."
    )
    write(
        pd.DataFrame(rows),
        out,
        "table_II_external_lesions",
        "Table II: external cohorts, crossings, ends and lesions",
        cap,
    )
    write(pd.DataFrame(rows_nohrf), out, "table_II_without_hrf", "Table II (without HRF)", cap)
    fig1a(out)
    fig_network(out)
    fig1b(data, out, None)
    if os.path.exists(os.path.join(OUT, "sweep", "sweep_per_image.csv")):
        fig1b(data, out, pd.read_csv(os.path.join(OUT, "sweep", "sweep_per_image.csv")))
    # 20. Fig. 2 qualitative
    import paper

    paper.fig3(
        paper.load_all()[0],
        out,
        models=("b1", "b2", "b3", "a5"),
        failure=False,
        support=False,
        name="fig2_qualitative",
        width=7.16,
    )
    supplementary()
    print("figures written to", out)


def supplementary():
    sup = d("supplementary")
    parts = [
        "# Supplementary material (analysis plan item 21, DECISIONS 23)\n",
        "Everything below except Table I's main comparisons is "
        + AFTER
        + ". ‡ B2 added after the test pass. "
        + SEC
        + "\n",
    ]
    order = ["main", "stats", "sweep", "cost", "checks", "supplementary"]
    for sub in order:
        for f in sorted(glob.glob(os.path.join(OUT, sub, "*.md"))):
            if os.path.basename(f) == "ALL_TABLES.md":
                continue
            parts.append(open(f, encoding="utf-8").read().replace("### ", "## ", 1) + "\n")
    hc = json.load(open(os.path.join(OUT, "checks", "head_check.json")))
    parts.append(
        "## Head check (A2)\n\n"
        + hc["criterion"]
        + ". In code since "
        + hc["criterion_in_code_since"]
        + ".\n\n| | recorded ("
        + hc["head_check_json_written"]
        + ") | rerun on validation |\n|---|---|---|\n"
        + "".join(
            f"| {k} | {hc['recorded'].get(k)} | {hc['rerun_on_validation'].get(k)} |\n"
            for k in (
                "angle_err_median_deg",
                "radius_err_px",
                "junction_two_bins_share",
                "segment_two_bins_share_control",
            )
        )
    )
    figs = sorted(os.path.relpath(f, OUT) for f in glob.glob(os.path.join(OUT, "*", "*.png")))
    parts.append("## Figures\n\n" + "".join(f"- {f}\n" for f in figs))
    open(os.path.join(sup, "ALL_TABLES.md"), "w", encoding="utf-8").write("\n".join(parts))


def fig1a(out):
    plt = setup_mpl()
    import torch
    from tangentnet.cgcp.propagation import CGCP
    from tangentnet.targets.v2 import render_bins

    S, R, g = 160, 1.5, 8
    yy, xx = np.mgrid[0:S, 0:S]
    c0 = S // 2
    t = xx - 20
    m = (np.abs(yy - c0) <= R) & (((t >= 0) & (t <= 50)) | ((t >= 50 + g) & (t <= 100)))
    ang = np.full((S, S, 3), np.nan, np.float32)
    ang[..., 0][m] = 0.0
    o = render_bins(ang, 12) * m[None]
    with torch.no_grad():
        C, _ = CGCP(checkpoint=False).support(
            torch.from_numpy(m.astype(np.float32))[None, None],
            torch.from_numpy(o)[None],
            torch.full((1, 1, S, S), R),
        )
    Cm = C[0].max(0)[0].numpy()
    fig, ax = plt.subplots(figsize=(3.5, 2.4))
    xs = np.arange(S)
    top = 1.3 * Cm.max()
    ax.fill_between(xs, 0, top, where=m[c0], color="#e8e8e8", step="mid", lw=0, label="vessel present")
    ax.plot(xs, Cm[c0], color=OI["blue"], lw=1.3, label="completion support C")
    gx, tip = int(20 + 50 + g / 2), 120
    ax.annotate(
        f"{g} px gap: C = {Cm[c0, gx]:.2f}",
        (gx, Cm[c0, gx]),
        (gx, 1.14 * Cm.max()),
        fontsize=8,
        ha="center",
        arrowprops=dict(arrowstyle="-", lw=0.6),
    )
    ax.annotate(
        "2 px past\nthe tip: C ≈ 0",
        (tip + 2, Cm[c0, tip + 2]),
        (tip + 6, 0.42 * Cm.max()),
        fontsize=8,
        arrowprops=dict(arrowstyle="-", lw=0.6),
    )
    ax.set_xlim(10, 158)
    ax.set_ylim(0, top)
    ax.tick_params(labelsize=8)
    ax.set_xlabel("position along the vessel (px)", fontsize=8)
    ax.set_ylabel("support C", fontsize=8)
    ax.set_title("(a) synthetic vessel, exact orientations", loc="left", fontsize=8.5)
    ax.legend(loc="lower left", fontsize=8, frameon=False, handlelength=1.2)
    savefig(fig, out, "fig1a_support_curve", width=3.5)
    plt.close(fig)


def fig_network(out):
    """Architecture diagram."""
    plt = setup_mpl()
    from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

    fig = plt.figure(figsize=(7.16, 2.2))
    ax = fig.add_axes([0.005, 0.0, 0.99, 1.0])
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 30)
    ax.axis("off")
    light = dict(enc="#DCEBF7", head="#FBE3C8", cgcp="#D5EFE6", io="#F2F2F2")

    def box(x, y, w, h, text, fc, bold=False):
        ax.add_patch(
            FancyBboxPatch(
                (x, y), w, h, boxstyle="round,pad=0.25,rounding_size=1.2", fc=fc, ec="#333333", lw=0.8
            )
        )
        ax.text(
            x + w / 2,
            y + h / 2,
            text,
            ha="center",
            va="center",
            fontsize=8,
            fontweight="bold" if bold else "normal",
            linespacing=1.15,
        )

    def arrow(x0, y0, x1, y1, txt=None, dy=1.2):
        ax.add_patch(
            FancyArrowPatch(
                (x0, y0),
                (x1, y1),
                arrowstyle="-|>",
                mutation_scale=8,
                lw=0.8,
                color="#333333",
                shrinkA=0,
                shrinkB=0,
            )
        )
        if txt:
            ax.text((x0 + x1) / 2, (y0 + y1) / 2 + dy, txt, ha="center", va="bottom", fontsize=8)

    box(0.6, 10.5, 12.4, 9, "fundus\nimage\n(FOV 960 px)", light["io"])
    box(15.6, 8, 17.6, 14, "U-Net with\nResNet-34\nencoder\n(ImageNet init)", light["enc"])
    box(36.5, 21, 16.5, 6.5, "vesselness p\n(1 channel)", light["head"])
    box(36.5, 11.75, 16.5, 6.5, "orientation o\n(12 bins, 15°)", light["head"])
    box(36.5, 2.5, 16.5, 6.5, "radius r\n(px)", light["head"])
    box(
        58.5,
        6,
        23,
        18,
        "CGCP refiner × 2\ntwo-sided support\nalong o; reach set\nby r (calibre gate)",
        light["cgcp"],
        bold=True,
    )
    box(86, 10.5, 13.5, 9, "vessel map\n(validation\nthreshold)", light["io"])
    arrow(13.6, 15, 15.0, 15)
    for y in (24.25, 15, 5.75):
        arrow(33.8, 15, 36.0, y)
    for y in (24.25, 15, 5.75):
        arrow(53.6, y, 58.0, 15 + (y - 15) * 0.45)
    arrow(82.1, 15, 85.5, 15)
    ax.text(
        45,
        0.2,
        "three output heads, trained with mask, orientation and radius losses",
        ha="center",
        fontsize=8,
        color="#333333",
    )
    savefig(fig, out, "fig_network", width=7.16)
    plt.close(fig)


def fig1b(data, out, sweepdf):
    plt = setup_mpl()
    from matplotlib.lines import Line2D

    labelled = ["b1", "b2", "b3", "b8", "a5"]
    legend_m = ["b7", "a11", "a2", "a4", "a6", "a7"]
    col = dict(
        b1=OI["black"],
        b2=OI["purple"],
        b3=OI["orange"],
        b7="#7f7f7f",
        b8=OI["sky"],
        a11="#8a7d00",
        a2="#7f7f7f",
        a4="#7f7f7f",
        a6="#7f7f7f",
        a7="#7f7f7f",
        a5=OI["vermillion"],
    )
    mk = dict(b7="P", a11="X", a2="s", a4="D", a6="v", a7="^")
    fig, ax = plt.subplots(figsize=(3.5, 3.3))
    pts = {}
    for m in labelled + legend_m:
        e = np.array([df["extension_px"].mean() for df in data.get(m, {}).get("fives_test", {}).values()])
        b = np.array([df["betti0_err"].mean() for df in data.get(m, {}).get("fives_test", {}).values()])
        if len(e):
            pts[m] = (e, b)
    if sweepdf is not None:
        sm = (
            sweepdf.groupby(["model", "threshold", "seed"])[["betti0_err", "extension_px"]]
            .mean()
            .groupby(["model", "threshold"])
            .mean()
            .reset_index()
        )
        for m, g in sm.groupby("model"):
            g = g.sort_values("threshold")
            ax.plot(g["extension_px"], g["betti0_err"], "-", color=col[m], lw=0.8, alpha=0.6, zorder=1)
            for t in (0.3, 0.9):
                gg = g[np.isclose(g["threshold"], t)]
                if len(gg):
                    ax.plot(gg["extension_px"], gg["betti0_err"], ".", color=col[m], ms=3, zorder=1)
                    if m == "a5":
                        ax.annotate(
                            f"{t:.1f}",
                            (gg["extension_px"].iloc[0], gg["betti0_err"].iloc[0]),
                            fontsize=7,
                            xytext=(4, -1) if t == 0.3 else (-3, 4),
                            ha="left" if t == 0.3 else "right",
                            textcoords="offset points",
                            color=col[m],
                        )
    handles = []
    for m, (e, b) in pts.items():
        single = len(e) == 1
        ax.errorbar(
            e.mean(),
            b.mean(),
            xerr=None if single else e.std(ddof=1),
            yerr=None if single else b.std(ddof=1),
            fmt=mk.get(m, "o"),
            ms=6.5 if m == "a5" else 4.5,
            mfc="white" if single else col[m],
            mec=col[m],
            ecolor=col[m],
            elinewidth=0.7,
            capsize=1.5,
            mew=0.9,
            zorder=3 if m in labelled else 2,
        )
        if m in labelled:
            off = dict(
                a5=(14, -17, "left"),
                b2=(-6, 7, "right"),
                b1=(6, 5, "left"),
                b8=(7, 5, "left"),
                b3=(-6, 6, "right"),
            )[m]
            ax.annotate(
                SHORT[m] + ("‡" if m == "b2" else ""),
                (e.mean(), b.mean()),
                textcoords="offset points",
                xytext=off[:2],
                ha=off[2],
                fontsize=8,
                fontweight="bold" if m == "a5" else "normal",
                color=col[m],
                zorder=5,
                arrowprops=dict(arrowstyle="-", lw=0.5, color=col[m]),
            )
        else:
            handles.append(
                Line2D(
                    [],
                    [],
                    ls="none",
                    marker=mk[m],
                    ms=4.5,
                    mfc=col[m],
                    mec=col[m],
                    label=SHORT[m] + "§" if m in EXTRA else SHORT[m],
                )
            )
    ax.legend(
        handles=handles,
        loc="upper left",
        fontsize=7,
        frameon=False,
        ncol=2,
        handletextpad=0.2,
        columnspacing=0.8,
        borderaxespad=0.2,
    )
    ax.set_xscale("log")
    ax.set_xlabel("extension length (px, log scale) ↓", fontsize=8)
    ax.set_ylabel("Betti-0 error ↓", fontsize=8)
    ax.tick_params(labelsize=8)
    from matplotlib.ticker import FixedLocator, NullFormatter, NullLocator

    ax.xaxis.set_major_locator(FixedLocator([50, 100, 200, 400]))
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0f}"))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.xaxis.set_minor_formatter(NullFormatter())
    lo, hi = ax.get_ylim()
    ax.set_ylim(lo - 0.06 * (hi - lo), hi + 0.25 * (hi - lo))
    xl = ax.get_xlim()
    ax.set_xlim(xl[0] / 1.08, xl[1])
    ax.set_title(
        "(b) FIVES test (n = 200)" + (": threshold curves" if sweepdf is not None else ""),
        loc="left",
        fontsize=8.5,
    )
    note = (
        "Broken pieces (Betti-0 error) against false growth (extension length); lower-left is better. Markers: frozen "
        "thresholds, mean ± s.d. over three seeds. B1, B2, B3, B8 and A5 are labelled; B7, A11 and the ablations A2, "
        "A4, A6, A7 are in the legend. ‡ B2 added after the test pass. " + SEC
    )
    if sweepdf is not None:
        note += (
            " Lines: thresholds 0.30–0.90 for B1, B2, B3, B8 and A5 (dots and labels at 0.3 and 0.9 for A5), "
            + AFTER
            + "."
        )
    name = "fig1b_tradeoff" + ("_with_threshold_curves" if sweepdf is not None else "")
    open(os.path.join(out, name + "_caption.md"), "w", encoding="utf-8").write(note + "\n")
    savefig(fig, out, name, width=3.5)
    plt.close(fig)


def cost(a):
    import torch
    from tangentnet.data import prepare_input, to_tensor_input
    from tangentnet.infer import predict
    from tangentnet.model import build_model

    out = d("cost")
    ids = sorted(r["id"] for r in load_index(os.path.join(CACHE, "fives")) if r["id"].startswith("test_"))[
        : a.n_images
    ]
    recs = [load_record(os.path.join(CACHE, "fives"), i)["rgb"] for i in ids]
    rows = []
    for m in ["b1", "b2", "b3", "b7", "b8", "a11", "a5", "a2", "a4", "a6", "a7"]:
        run = f"{m}_s0" if m != "b8" else "b1_s0"
        rd = os.path.join(RUNS, run)
        cfg = dict(json.load(open(os.path.join(rd, "config.json"))), pretrained=0)
        dev = torch.device("cuda")
        model = build_model(cfg).to(dev).eval()
        model.load_state_dict(
            torch.load(os.path.join(rd, "best.pt"), map_location=dev, weights_only=False)["model"]
        )
        nparam = sum(p.numel() for p in model.parameters())
        sp = []
        for rr in sorted(glob.glob(os.path.join(RUNS, f"{m if m != 'b8' else 'b1'}_s*", "log.jsonl"))):
            v = [json.loads(l).get("sec_per_it") for l in open(rr) if '"sec_per_it"' in l]
            sp += [x for x in v if x]
        x0 = to_tensor_input(prepare_input(recs[0]))
        predict(model, x0, "whole", True)  # warm-up
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        ts = []
        for rgb in recs:
            x = to_tensor_input(prepare_input(rgb))
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            p, _, _ = predict(model, x, "whole", True)
            torch.cuda.synchronize()
            ts.append(time.perf_counter() - t0)
        peak = torch.cuda.max_memory_allocated() / 1e9
        extra = ""
        if m == "b8":
            from b8_gap_closing import close_gaps

            t0 = time.perf_counter()
            for rid in ids[:5]:
                fov = load_record(os.path.join(CACHE, "fives"), rid)["fov"] > 0
                pr = np.load(os.path.join(RUNS, "b1_s0", "pred", "fives_test", f"{rid}.npz"))["prob"].astype(
                    np.float32
                )
                close_gaps(pr, thr_of("b1_s0"), fov)
            extra = f" + gap closing {(time.perf_counter() - t0) / 5:.2f} s/image on CPU"
        rows.append(
            {
                "Model": NAME[m],
                "Parameters (M)": f"{nparam / 1e6:.2f}",
                "Training s/it (median, A30)": f"{np.median(sp):.3f}" if sp else "—",
                "Inference s/image (GPU, median)": f"{np.median(ts):.3f}" + extra,
                "Peak GPU memory, inference (GB)": f"{peak:.2f}",
            }
        )
        del model
        torch.cuda.empty_cache()
        print(rows[-1], flush=True)
    write(
        pd.DataFrame(rows),
        out,
        "cost_table",
        "Cost table",
        f"Parameters of the seed-0 network. Training seconds per iteration: median of the values logged during training "
        f"(batch 8, AMP; two to four trainings shared the two A30s, so these are not isolated timings). Inference: "
        f"whole-image forward pass at 960 px with AMP on one A30, median over {len(ids)} FIVES test images after one "
        f"warm-up; the GPU was shared with other users' jobs at the time ({ist(time.time())}), so times are upper bounds. "
        f"B8 = B1's network + CPU gap closing.",
        highlight="A5 TangentNet",
    )


SECRET_PAT = re.compile(
    r"(BEGIN [A-Z ]*PRIVATE KEY|password|passwd|secret|token|api[_-]?key|https?_proxy|/home/[a-z]+|"
    r"C:\\\\Users|10\.\d+\.\d+\.\d+|@[a-z0-9.-]+\.(?:com|in|edu))",
    re.I,
)


def release(a):
    out = d("release")
    import shutil
    import zipfile

    tmp = os.path.join(out, "tangentnet-final-v1")
    if os.path.exists(tmp):
        shutil.rmtree(tmp)
    os.makedirs(tmp)
    z = os.path.join(out, "archive.zip")
    r = sh(["git", "archive", "--format=zip", "-o", z, "final-v1"])
    if r.returncode:
        sys.exit(r.stderr)
    zipfile.ZipFile(z).extractall(tmp)
    os.remove(z)
    removed = []
    for dp, _, fs in os.walk(tmp):
        for f in fs:
            p = os.path.join(dp, f)
            rel = os.path.relpath(p, tmp)
            if f.endswith(".log") or rel in ("SERVER_RUN.md", "status.sh", "setup_server.sh"):
                os.remove(p)
                removed.append(rel)
    prefix = ROOT.rstrip("/") + "/"
    for dp, _, fs in os.walk(tmp):
        for f in fs:
            p = os.path.join(dp, f)
            try:
                txt = open(p, encoding="utf-8").read()
            except (UnicodeDecodeError, OSError):
                continue
            if prefix in txt:
                open(p, "w", encoding="utf-8").write(txt.replace(prefix, ""))
    json.dump(
        dict(removed=removed, paths_made_relative=prefix),
        open(os.path.join(out, "release_changes.json"), "w"),
        indent=1,
    )
    hits = []
    for dp, _, fs in os.walk(tmp):
        for f in fs:
            p = os.path.join(dp, f)
            try:
                txt = open(p, encoding="utf-8").read()
            except (UnicodeDecodeError, OSError):
                continue
            for i, line in enumerate(txt.splitlines(), 1):
                for mt in SECRET_PAT.finditer(line):
                    hits.append(
                        dict(file=os.path.relpath(p, tmp), line=i, match=mt.group(0), text=line.strip()[:160])
                    )
    pd.DataFrame(hits).to_csv(os.path.join(out, "release_scan.csv"), index=False)
    frz = os.path.join(tmp, "frozen_runs.json")
    env = sh([os.path.join(ROOT, ".venv", "bin", "pip"), "freeze"]).stdout
    open(os.path.join(tmp, "requirements-lock.txt"), "w").write(env)
    open(os.path.join(tmp, "RELEASE_NOTES.md"), "w").write(
        "# TangentNet code release (tag final-v1)\n\n"
        "Code, configs, the FIVES split file (`configs/split_fives.json`) and `DECISIONS.md` exactly as tagged `final-v1` "
        "(the frozen state before the single test pass), plus `requirements-lock.txt` (pip freeze of the training "
        "environment, Python "
        + sys.version.split()[0]
        + "). No data, checkpoints, predictions or logs are included.\n\n"
        "Third-party code: `tangentnet/frunet.py` is adapted from FR-UNet (MIT licence); keep its notice.\n\n"
        "Datasets must be downloaded from their sources (FIVES, STARE, CHASE_DB1, HRF, IDRiD); see the README for paths.\n"
    )
    print(
        "release copy:", tmp, "| scan hits:", len(hits), "| frozen_runs.json included:", os.path.exists(frz)
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument(
        "what", choices=["checks", "coverage", "stats", "sweep", "figures", "cost", "release", "all"]
    )
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--n_images", type=int, default=20)
    ap.add_argument("--redo", default="", help="sweep: recompute these models in the cached per-image file")
    a = ap.parse_args()
    steps = dict(
        checks=[checks],
        coverage=[coverage],
        stats=[stats],
        sweep=[sweep],
        figures=[figures],
        cost=[cost],
        release=[release],
        all=[checks, coverage, stats, sweep, figures],
    )[a.what]
    for f in steps:
        print(f"=== {f.__name__}", flush=True)
        f(a)


if __name__ == "__main__":
    main()
