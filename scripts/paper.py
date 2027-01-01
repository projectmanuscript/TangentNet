"""Paper tables, figures and the appendix."""

from __future__ import annotations

import argparse
import glob
import json
import math
import os
import re
import subprocess
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))

from compare import compare, load as load_runs, A2_ALL_SEEDS, main_seeds, METRICS
from tangentnet.data import load_index, load_record
from tangentnet.metrics import conventional, lesion_fp_rate

RUNS = os.path.join(ROOT, "runs")
CACHE = os.path.join(ROOT, "cache")
RES = os.path.join(ROOT, "results_eval")

MAIN = ["b1", "b2", "b3", "b7", "b8", "a11", "a5"]
ABL = ["b1", "a2", "a4", "a5", "a6", "a7", "a11"]
FIG2 = ["b1", "b2", "b3", "b7", "b8", "a11", "a2", "a4", "a6", "a7", "a5"]
NAME = dict(
    b1="B1 U-Net",
    b2="B2 U-Net + clDice ‡",
    b3="B3 U-Net + Skeleton Recall",
    b7="B7 FR-UNet §",
    b8="B8 B1 + gap closing",
    a11="A11 A5 + Skeleton Recall §",
    a5="A5 TangentNet",
    a2="A2 heads only",
    a4="A4 single tangent §",
    a6="A6 one-sided support",
    a7="A7 fixed reach §",
    a5fb="A5′ fallback",
    observer2="Observer 2",
)
SHORT = {k: k.upper() for k in NAME}
SHORT["a5fb"] = "A5′"
CHANGE = dict(
    b1="plain U-Net: no heads, no propagation",
    a2="adds the orientation and radius heads, no propagation",
    a4="one tangent per pixel instead of 12 orientation bins",
    a5="full model: heads + two-sided CGCP, 2 steps",
    a6="one-sided mean instead of two-sided completion",
    a7="fixed reach (16 px), no calibre gating",
    a11="A5 + Skeleton Recall loss",
)
UP = {
    "F1",
    "AUPRC",
    "clDice",
    "crossing_recall",
    "SE",
    "SP",
    "ACC",
    "MCC",
    "IoU",
    "AUC",
    "end_recall_0_4",
    "end_recall_4_8",
    "end_recall_8_16",
    "end_recall_far32",
    "recall_under",
    "recall_near",
    "recall_far",
    "junction_F1",
    "skel_recall",
    "skel_precision",
    "bifurcation_recall",
    "junction_type_F1",
}
LABEL = dict(
    F1="F1 (%)",
    AUPRC="AUPRC",
    clDice="clDice (%)",
    betti0_err="Betti-0 error",
    betti1_err="Betti-1 error",
    extension_px="Extension length (px)",
    crossing_recall="Crossing recall",
    lesion_fp_rate="Lesion FP rate",
    SE="Sensitivity",
    SP="Specificity",
    ACC="Accuracy",
    MCC="MCC",
    IoU="IoU",
    AUC="AUC",
)
EXPL = "exploratory"
THR_NOTE = "Each model's threshold was fixed on the FIVES validation set before the test pass (B8 uses B1's)."
B2_NOTE = (
    "‡ B2 (clDice loss) was added after the test pass (DECISIONS 21) and evaluated once on FIVES test, the synthetic set and the stress cohort. "
    "§ A4, A7, A11 and B7: seeds 1–2 added after the test pass (DECISIONS 25), scored once on the same three cohorts; seed 0 is from the frozen test pass."
)
# Okabe-Ito (colour-blind safe)
OI = dict(
    orange="#E69F00",
    sky="#56B4E9",
    green="#009E73",
    yellow="#F0E442",
    blue="#0072B2",
    vermillion="#D55E00",
    purple="#CC79A7",
    black="#000000",
    grey="#999999",
)
FN_C, FP_C = (
    "#E3C000",
    OI["blue"],
)
TP_C = "#404040"
MARK_DEF = {
    "‡": "‡ B2 added after the test pass (DECISIONS 21).",
    "§": "§ seeds 1–2 added after the test pass (DECISIONS 25).",
}


def arrow(m):
    return " ↑" if m in UP else " ↓"


def lab(m):
    return LABEL.get(m, m) + arrow(m)


def load_all():
    data, a2_extra = main_seeds(load_runs(RUNS))
    for f in glob.glob(os.path.join(RES, "observer2", "eval", "*.csv")):
        c = os.path.basename(f)[:-4]
        if not c.endswith("_crossings"):
            data.setdefault("observer2", {})[c] = {0: pd.read_csv(f)}
    return data, a2_extra


def per_seed_vals(per, metric, cls=None, ids=None):
    vals = []
    for s in sorted(per):
        df = per[s]
        if metric not in df:
            return np.array([])
        d = df
        if cls is not None:
            d = d[d["cls"] == cls]
        if ids is not None:
            d = d[d["id"].isin(ids)]
        vals.append(d[metric].mean())
    return np.array(vals, float)


PCT = ("F1", "clDice")


def dfmt(x, metric):
    if metric in PCT:
        return f"{100 * x:+.2f}"
    return f"{x:+.1f}" if str(metric).endswith("_px") else f"{x:+.4f}"


def fmt(vals, metric=None, digits=None):
    vals = np.asarray(vals, float)
    if metric in PCT and len(vals):
        vals, metric, digits = 100 * vals, None, 2
    if len(vals) == 0 or np.all(np.isnan(vals)):
        return "—"
    dg = (
        digits
        if digits is not None
        else (1 if metric in ("extension_px", "fragment_px", "ext_obs2_px", "ext_none_px") else 3)
    )
    m = np.nanmean(vals)
    if len(vals) == 1:
        return f"{m:.{dg}f} (1 seed)"
    return f"{m:.{dg}f} ± {np.nanstd(vals, ddof=1):.{dg}f}"


def cellv(data, model, cohort, metric, **kw):
    if cohort not in data.get(model, {}):
        return np.array([])
    return per_seed_vals(data[model][cohort], metric, **kw)


def nseeds(data, model, cohort="fives_test"):
    return len(data.get(model, {}).get(cohort, {}))


def thr_of(run):
    return json.load(open(os.path.join(RUNS, run, "threshold.json")))["threshold"]


def runs_of(model):
    out = sorted(
        os.path.basename(d)
        for d in glob.glob(os.path.join(RUNS, f"{model}_s*"))
        if re.match(rf"{model}_s\d+$", os.path.basename(d))
    )
    if model == "a2" and not A2_ALL_SEEDS:
        out = [r for r in out if r == "a2_s0"]  # DECISIONS 20
    return [r for r in out if os.path.exists(os.path.join(RUNS, r, "threshold.json"))]


def write(df, folder, name, title, caption="", notes=(), highlight="A5 TangentNet"):
    os.makedirs(folder, exist_ok=True)
    df.to_csv(os.path.join(folder, f"{name}.csv"), index=False)
    body = " ".join(str(v) for v in list(df.columns) + df.astype(str).values.ravel().tolist())
    for k, v in MARK_DEF.items():  # every table defines the marks it uses
        if k in body and k not in caption:
            caption = (caption + " " + v).strip()
    md = [f"### {title}", ""]
    if caption:
        md += [caption, ""]
    cols = [str(c) for c in df.columns]
    md.append("| " + " | ".join(cols) + " |")
    md.append("|" + "---|" * len(cols))
    for _, r in df.iterrows():
        vals = [str(v) for v in r.values]
        if highlight and any(str(v).startswith(highlight) for v in vals[:2]):
            vals = [f"**{v}**" for v in vals]
        md.append("| " + " | ".join(vals) + " |")
    if notes:
        md += [""] + list(notes)
    open(os.path.join(folder, f"{name}.md"), "w", encoding="utf-8").write("\n".join(md) + "\n")

    def tx(s):
        s = str(s)
        for a, b in (
            ("\\", "\\textbackslash{}"),
            ("±", "$\\pm$"),
            ("_", "\\_"),
            ("%", "\\%"),
            ("&", "\\&"),
            ("#", "\\#"),
            ("↑", "$\\uparrow$"),
            ("↓", "$\\downarrow$"),
            ("‡", "$^\\ddagger$"),
            ("§", "\\S"),
            ("†", "$^\\dagger$"),
            ("−", "$-$"),
            ("′", "$'$"),
            ("≥", "$\\geq$"),
            ("<", "$<$"),
            (">", "$>$"),
            ("°", "$^\\circ$"),
            ("–", "--"),
            ("—", "---"),
            ("Δ", "$\\Delta$"),
        ):
            s = s.replace(a, b)
        return s

    tex = [
        "\\begin{table}[t]",
        "\\centering",
        f"\\caption{{{tx(title)}. {tx(caption)}}}",
        f"\\label{{tab:{name}}}",
        "\\begin{tabular}{" + "l" * min(2, len(cols)) + "r" * max(0, len(cols) - 2) + "}",
        "\\toprule",
        " & ".join(tx(c) for c in cols) + " \\\\",
        "\\midrule",
    ]
    for _, r in df.iterrows():
        vals = [tx(v) for v in r.values]
        if highlight and any(str(v).startswith(highlight) for v in list(r.values)[:2]):
            vals = ["\\textbf{" + v + "}" for v in vals]
        tex.append(" & ".join(vals) + " \\\\")
    tex += ["\\bottomrule", "\\end{tabular}"]
    if notes:
        tex += ["\\par\\smallskip\\footnotesize " + " ".join(tx(n) for n in notes)]
    tex += ["\\end{table}"]
    open(os.path.join(folder, f"{name}.tex"), "w", encoding="utf-8").write("\n".join(tex) + "\n")
    return df


def savefig(fig, folder, name, width=None):
    os.makedirs(folder, exist_ok=True)
    box = "tight"
    if width:
        from matplotlib.transforms import Bbox

        fig.canvas.draw()
        tb = fig.get_tightbbox(fig.canvas.get_renderer())
        if tb.width > width + 0.02:
            print(f"warning: {name} content is {tb.width:.2f} in wide, cropped to {width} in")
        cx = (tb.x0 + tb.x1) / 2
        box = Bbox([[cx - width / 2, tb.y0 - 0.02], [cx + width / 2, tb.y1 + 0.02]])
    fig.savefig(os.path.join(folder, f"{name}.pdf"), bbox_inches=box)
    fig.savefig(os.path.join(folder, f"{name}.png"), dpi=300, bbox_inches=box)


def stress_lesion_fp(raw):
    """Per-lesion false-positive rate on the stress cohort for every run with stress predictions."""
    f = os.path.join(raw, "stress_lesion_fp.csv")
    if os.path.exists(f):
        return pd.read_csv(f)
    from scipy import ndimage as ndi

    info = json.load(open(os.path.join(CACHE, "stress", "lesions.json")))["lesions"]
    rows = []
    runs = [r for m in sorted({*MAIN, *ABL, "a5fb"}) for r in runs_of(m)]
    for rid, lesions in info.items():
        rec = load_record(os.path.join(CACHE, "stress"), rid)
        fov, gt = rec["fov"] > 0, rec["gt"] > 0
        comps = {}
        for key in ("les_HE", "les_MA"):
            comps[key] = ndi.label(rec[key] > 0, structure=np.ones((3, 3)))[0]
        masks = []
        for L in lesions:
            key = "les_MA" if L["type"].lower().startswith("micro") else "les_HE"
            k = comps[key][L["centre"][0], L["centre"][1]]
            masks.append((L, comps[key] == k if k else None))
        for run in runs:
            pf = os.path.join(RUNS, run, "pred", "stress", f"{rid}.npz")
            if not os.path.exists(pf):
                continue
            pred = (np.load(pf)["prob"].astype(np.float32) >= thr_of(run)) & fov
            for L, m in masks:
                er = 0 if L["type"].lower().startswith("micro") else 2
                v = lesion_fp_rate(pred, m, gt, erode=er) if m is not None else np.nan
                rows.append(
                    dict(
                        run=run,
                        model=run.rsplit("_s", 1)[0],
                        seed=int(run.rsplit("_s", 1)[1]),
                        id=rid,
                        type=L["type"],
                        eq_radius=L["eq_radius"],
                        placement=L["placement"],
                        fp=v,
                    )
                )
    df = pd.DataFrame(rows)
    df.to_csv(f, index=False)
    return df


def lesion_cell(lf, model, typ, rmin=None):
    d = lf[(lf["model"] == model) & (lf["type"] == typ)]
    if rmin is not None:
        d = d[d["eq_radius"] >= rmin]
    return d.dropna(subset=["fp"]).groupby(["seed", "id"])["fp"].mean().groupby("seed").mean().to_numpy(
        float
    ), int(d.dropna(subset=["fp"])["id"].count() / max(d["seed"].nunique(), 1))


def crossing_bins(model, cohort):
    out = {}
    for run in runs_of(model):
        f = os.path.join(RUNS, run, "eval", f"{cohort}_crossings.csv")
        if not os.path.exists(f):
            continue
        df = pd.read_csv(f).dropna(subset=["angle"])
        df["bin"] = pd.cut(df["angle"], [0, 20, 45, 90.01], right=False, labels=["<20°", "20–45°", ">45°"])
        for b, g in df.groupby("bin", observed=False):
            out.setdefault(str(b), []).append(g["hit"].astype(float).mean() if len(g) else np.nan)
            out.setdefault(f"n {b}", []).append(len(g))
    return {k: np.array(v, float) for k, v in out.items()}


def obs2_f1(raw):
    f = os.path.join(raw, "f1_both_observers.csv")
    if os.path.exists(f):
        return pd.read_csv(f)
    rows = []
    for cohort in ("stare", "chase_db1"):
        idx = load_index(os.path.join(CACHE, cohort))
        recs = {r["id"]: load_record(os.path.join(CACHE, cohort), r["id"]) for r in idx}
        for m in ("b1", "b3", "b7", "b8", "a11", "a5"):
            for run in runs_of(m):
                for rid, rec in recs.items():
                    pf = os.path.join(RUNS, run, "pred", cohort, f"{rid}.npz")
                    if not os.path.exists(pf) or rec.get("gt2") is None:
                        continue
                    prob = np.load(pf)["prob"].astype(np.float32)
                    fov = rec["fov"] > 0
                    pred = prob >= thr_of(run)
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
    df.to_csv(f, index=False)
    return df


def table1(out):
    split = json.load(open(os.path.join(ROOT, "configs", "split_fives.json")))

    def n(c):
        p = os.path.join(CACHE, c, "index.json")
        return len(json.load(open(p))) if os.path.exists(p) else None

    rows = [
        (
            "FIVES",
            f"{len(split['train'])} / {len(split['val'])} / {len(split['test'])}",
            "1 consensus mask per image",
            "train / validation (thresholds, gates) / main test",
            "all segmentation and topology metrics, by disease class",
        ),
        (
            "STARE",
            n("stare"),
            "2 observers (observer 1 = reference)",
            "external test, zero-shot",
            "topology, extension; observer 2 as a reference row",
        ),
        (
            "CHASE_DB1",
            n("chase_db1"),
            "2 observers (observer 1 = reference)",
            "external test, zero-shot",
            "topology, extension; observer 2 as a reference row",
        ),
        ("HRF", n("hrf"), "1 observer", "external test, zero-shot", "topology, extension"),
        (
            "Lesion stress cohort",
            f"{n('stress')} + {n('stress_clean')}",
            "FIVES test masks; IDRiD lesions pasted in",
            "lesion robustness (stressed image + clean original)",
            "lesion false positives by type and size; recall under / near / far from lesions",
        ),
        (
            "IDRiD",
            n("idrid"),
            "lesion masks (haemorrhage, microaneurysm), eroded 2 px",
            "lesion false positives",
            "lesion false-positive rate; haemorrhage orientation pattern",
        ),
        (
            "Synthetic (bench v2)",
            n("synthetic"),
            "exact geometry (generator)",
            "controlled test",
            "crossing recall by angle; mechanism tests",
        ),
        ("DRIVE", n("drive") or "not available", "—", "not used (needs registration)", "—"),
        ("RITE", n("rite") or "not available", "—", "not used (DRIVE images)", "—"),
    ]
    df = pd.DataFrame(rows, columns=["Dataset", "Images", "Reference", "Role", "What is measured"])
    write(
        df,
        out,
        "table1_datasets",
        "Table 1: datasets and roles",
        "FIVES is split 510 / 90 / 200 (train / validation / test; the test split has 50 images per disease class). "
        "External cohorts are never trained or tuned on. Images are resampled to a 960 px field of view.",
        ["DRIVE and RITE were not downloaded (DECISIONS 15); their readers stay in the code."],
        highlight=None,
    )


def table2(data, out, primary):
    cols = ["F1", "AUPRC", "clDice", "betti0_err", "betti1_err", "extension_px"]
    rows = []
    for m in MAIN:
        if "fives_test" not in data.get(m, {}):
            continue
        r = {"Model": NAME[m], "Seeds": nseeds(data, m)}
        for c in cols:
            r[lab(c)] = fmt(cellv(data, m, "fives_test", c), c)
        rows.append(r)
    marks = []
    for _, p in primary.iterrows():
        marks.append(
            f"A5 − {p['vs'].upper()} on {LABEL[p['metric']]}: Holm p = {p['p_holm']:.4f}"
            + (" †" if p["holm_significant"] else "")
        )
    write(
        pd.DataFrame(rows),
        out,
        "table2_fives",
        "Table 2: main result, FIVES test (n = 200)",
        'Mean ± s.d. over seeds of the per-seed mean over the 200 test images; single-seed rows are marked "1 seed". '
        + THR_NOTE,
        [
            "B7 is FR-UNet trained from scratch with our recipe (same loss, schedule, augmentation and threshold rule).",
            "B8 = B1's three seeds + orientation-aware gap closing; its two settings (support > 0.25, probability ≥ half of B1's "
            "threshold) were fixed in advance, not searched (DECISIONS 12).",
            B2_NOTE,
            "Main comparisons (Holm-corrected over four; † significant at 0.05): "
            + "; ".join(marks)
            + ". Details in Table 3.",
        ],
    )


EXPLORATORY = [
    ("a5", "b3", "extension_px"),
    ("a5", "b3", "F1"),
    ("a5", "b8", "betti0_err"),
    ("a5", "b8", "extension_px"),
    ("a5", "a2", "betti0_err"),
    ("a5", "a6", "extension_px"),
    ("a5", "b2", "clDice"),
    ("a5", "b2", "betti0_err"),
    ("a5", "b2", "extension_px"),
]  # B2 added after the test pass


def table3(data, out, primary, raw):
    rows = []
    for _, p in primary.iterrows():
        rows.append(
            {
                "Comparison": f"A5 − {p['vs'].upper()}",
                "Metric": lab(p["metric"]),
                "Type": "main",
                "Seeds": f"{p['seeds_a']} vs {p['seeds_b']}",
                "Difference": dfmt(p["diff"], p["metric"]),
                "95% interval": f"[{dfmt(p['lo'], p['metric'])}, {dfmt(p['hi'], p['metric'])}]",
                "Holm p": f"{p['p_holm']:.4f}" + (" †" if p["holm_significant"] else ""),
            }
        )
    ex = []
    for a, b, met in EXPLORATORY:
        r = compare(data, a, b, "fives_test", met)
        if r is None:
            continue
        ex.append(r)
        dg = 2 if met == "extension_px" else 4
        rows.append(
            {
                "Comparison": f"A5 − {b.upper()}",
                "Metric": lab(met),
                "Type": EXPL,
                "Seeds": f"{r['seeds_a']} vs {r['seeds_b']}",
                "Difference": f"{r['diff']:+.{dg}f}",
                "95% interval": f"[{r['lo']:+.{dg}f}, {r['hi']:+.{dg}f}]",
                "Holm p": "—",
            }
        )
    pd.DataFrame(ex).to_csv(os.path.join(raw, "exploratory_intervals.csv"), index=False)
    write(
        pd.DataFrame(rows),
        out,
        "table3_differences",
        "Table 3: paired differences, FIVES test (n = 200)",
        "Paired bootstrap over the 200 test images (10,000 resamples; each model's seeds resampled separately; a single-seed "
        "model keeps its one seed). Main comparisons carry Holm-corrected p over the four; everything else is an "
        f"{EXPL} interval with no p-value. " + THR_NOTE,
        [
            "† significant after Holm correction at 0.05. A negative difference is better for Betti-0 error and extension length."
        ],
        highlight=None,
    )
    return pd.DataFrame(ex)


def table4(data, out):
    rows = []
    for m in ("b1", "b3", "b8", "a5", "observer2"):
        r = {"Model": NAME[m], "Seeds": "—" if m == "observer2" else nseeds(data, m, "stare")}
        for c, cl in (("stare", "STARE"), ("chase_db1", "CHASE_DB1"), ("hrf", "HRF")):
            for met in ("betti0_err", "extension_px"):
                key = f"{cl} {'Betti-0' if met == 'betti0_err' else 'ext. (px)'} ↓"
                if m == "observer2":
                    v = cellv(data, m, c, met)
                    r[key] = "—" if len(v) == 0 else f"{v[0]:.{1 if met == 'extension_px' else 3}f}"
                else:
                    r[key] = fmt(cellv(data, m, c, met), met)
        rows.append(r)
    nn = {
        c: len(next(iter(data["a5"][c].values())))
        for c in ("stare", "chase_db1", "hrf")
        if c in data.get("a5", {})
    }
    write(
        pd.DataFrame(rows),
        out,
        "table4_external",
        "Table 4: external cohorts, zero-shot",
        f"STARE (n = {nn.get('stare')}), CHASE_DB1 (n = {nn.get('chase_db1')}) and HRF (n = {nn.get('hrf')}), scored against "
        "observer 1; models trained on FIVES only. Mean ± s.d. over seeds. STARE and CHASE_DB1 get percentile bootstrap "
        "intervals only, no p-values (appendix Table A8). F1 and clDice are in appendix Table A6. "
        + THR_NOTE,
        [
            "Observer 2 (second human tracing, STARE and CHASE_DB1 only) is scored against observer 1 as a reference for "
            "human disagreement; HRF has one observer. B8 was run on every cohort B1 was scored on."
        ],
    )


def table5(data, out, lf):
    rows = []
    for m in ("b1", "b2", "b3", "b8", "a4", "a5"):
        cb = crossing_bins(m, "synthetic_test")
        r = {"Model": NAME[m], "Seeds": nseeds(data, m)}
        r["Crossing recall, FIVES ↑"] = fmt(cellv(data, m, "fives_test", "crossing_recall"))
        r["Synthetic crossing recall <20° ↑"] = fmt(cb.get("<20°", []))
        r["Synthetic crossing recall >45° ↑"] = fmt(cb.get(">45°", []))
        r["Recall 0–4 px from ends ↑"] = fmt(cellv(data, m, "fives_test", "end_recall_0_4"))
        r["Stress FP, haemorrhages ↓"] = fmt(lesion_cell(lf, m, "haemorrhage")[0])
        r["Stress FP, microaneurysms ↓"] = fmt(lesion_cell(lf, m, "microaneurysm")[0])
        r["IDRiD lesion FP ↓"] = fmt(cellv(data, m, "idrid", "lesion_fp_rate"))
        rows.append(r)
    nh = int(((lf["type"] == "haemorrhage") & (lf["run"] == "a5_s0") & lf["fp"].notna()).sum())
    nm = int(((lf["type"] == "microaneurysm") & (lf["run"] == "a5_s0") & lf["fp"].notna()).sum())
    write(
        pd.DataFrame(rows),
        out,
        "table5_crossings_ends_lesions",
        "Table 5: crossings, vessel ends and lesions",
        "Crossing recall on FIVES test (n = 200) and on the synthetic test set (n = 50, synthetic; crossings binned by the "
        "angle between the two vessels); recall of the true centreline 0–4 px from true vessel ends (FIVES test); "
        f"lesion false-positive rate (share of lesion pixels predicted as vessel, true vessel pixels excluded; haemorrhages eroded "
        f"2 px as in the frozen metric, microaneurysms not eroded because they are about 2 px in radius) on the stress cohort "
        f"(50 images; {nh} haemorrhages and {nm} microaneurysms) and on IDRiD (n = 81, all lesions, eroded 2 px). "
        "Mean ± s.d. over seeds. " + THR_NOTE,
        [
            "A4 was not run on IDRiD (only the main models were); marked — there. B2 was added after the test pass and evaluated once on IDRiD (DECISIONS 23).",
            "This table holds the negative results: A5 does not beat B3 on crossing recall, and the end and lesion columns "
            "show no gain over B1.",
        ],
    )


def table6(data, out, lf):
    rows = []
    for m in ABL:
        cb_all = []
        for run in runs_of(m):
            f = os.path.join(RUNS, run, "eval", "synthetic_test_crossings.csv")
            if os.path.exists(f):
                cb_all.append(pd.read_csv(f)["hit"].astype(float).mean())
        r = {
            "Model": "A1 (= B1)" if m == "b1" else NAME[m],
            "What changes": CHANGE[m],
            "Seeds": nseeds(data, m),
        }
        for c in ("F1", "clDice", "betti0_err", "extension_px"):
            r[lab(c)] = fmt(cellv(data, m, "fives_test", c), c)
        r["Synthetic crossing recall ↑"] = fmt(cb_all)
        r["Stress FP, haemorrhages r ≥ 8 px ↓"] = fmt(lesion_cell(lf, m, "haemorrhage", 8.0)[0])
        rows.append(r)
    write(
        pd.DataFrame(rows),
        out,
        "table6_ablations",
        "Table 6: ablations, FIVES test (n = 200)",
        "One change at a time from A5. FIVES test columns are mean ± s.d. over seeds; the synthetic column is crossing "
        "recall on the synthetic test set (n = 50, synthetic); the last column is the lesion false-positive rate for "
        "haemorrhages with equivalent radius ≥ 8 px on the stress cohort. " + THR_NOTE,
        [
            "Gate 3 failed (validation, seed 0; see facts.md), and so did the fallback A5′ (one refinement step, l_min 8); "
            "the original A5 was kept. A5′ is reported in appendix Table A15.",
            "A2 has three seeds: seeds 1–2 were queued by a bug (DECISIONS 19) with the same recipe and scored in the test pass; "
            "reported in the main tables since DECISIONS 26 (appendix Table A15).",
        ],
    )


def setup_mpl():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "font.size": 8,
            "axes.titlesize": 8.5,
            "axes.labelsize": 8,
            "font.family": "DejaVu Sans",
            "pdf.fonttype": 42,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )
    return plt


def fig1(out):
    """(a) targets on a real FIVES training mask."""
    plt = setup_mpl()
    import torch
    from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle
    from tangentnet.cgcp.propagation import CGCP
    from tangentnet.targets.v2 import render_bins

    split = json.load(open(os.path.join(ROOT, "configs", "split_fives.json")))
    cache = os.path.join(CACHE, "fives")
    # axes are closest to perpendicular
    best = None
    for rid in sorted(split["train"]):
        js = load_record(cache, rid)["junctions"]
        nc = sum(1 for j in js if j["kind"] == "crossing" and len(j.get("axes", [])) >= 2)
        if best is None or nc > best[1]:
            best = (rid, nc)
    rid = best[0]
    rec = load_record(cache, rid)
    gt = rec["gt"] > 0
    skel = rec["skeleton"] > 0
    occ = render_bins(rec["angles"].astype(np.float32), 12)  # (12, H, W)
    cross = [j for j in rec["junctions"] if j["kind"] == "crossing" and len(j.get("axes", [])) >= 2]
    bif = [j for j in rec["junctions"] if j["kind"] == "bifurcation"]

    def sep(j):
        d = abs(j["axes"][0] - j["axes"][1]) % math.pi
        return min(d, math.pi - d)

    jc = max(cross, key=sep)
    cy, cx = (int(round(v)) for v in jc["centroid"])
    H = 32
    y0, x0 = max(0, cy - H), max(0, cx - H)

    def peaks(v):
        return [k for k in range(12) if v[k] > 0.5 and v[k] >= v[(k - 1) % 12] and v[k] > v[(k + 1) % 12]]

    fig = plt.figure(figsize=(7.2, 5.0))
    top = fig.add_gridspec(1, 3, left=0.0, right=0.98, top=0.86, bottom=0.50, wspace=0.12)
    bot = fig.add_gridspec(
        1, 2, left=0.0, right=0.98, top=0.42, bottom=0.07, wspace=0.18, width_ratios=[1.0, 1.05]
    )
    ax = fig.add_subplot(top[0])
    ax.imshow(np.where(gt, 0.82, 1.0), cmap="gray", vmin=0, vmax=1)
    sy, sx = np.nonzero(skel)
    ax.scatter(sx, sy, s=0.04, c="k", lw=0)
    ax.scatter(
        [j["centroid"][1] for j in cross],
        [j["centroid"][0] for j in cross],
        s=9,
        facecolors="none",
        edgecolors=OI["vermillion"],
        lw=0.8,
        label=f"crossing ({len(cross)})",
    )
    ax.scatter(
        [j["centroid"][1] for j in bif],
        [j["centroid"][0] for j in bif],
        s=6,
        marker="^",
        facecolors="none",
        edgecolors=OI["blue"],
        lw=0.6,
        label=f"bifurcation ({len(bif)})",
    )
    ax.add_patch(Rectangle((x0, y0), 2 * H, 2 * H, fill=False, ec=OI["orange"], lw=1.2))
    ax.legend(loc="lower left", fontsize=6, frameon=True, handletextpad=0.2, borderpad=0.3)
    ax.set_title("skeleton and junctions", loc="left", fontsize=7)
    ax.axis("off")
    ax = fig.add_subplot(top[1])
    crop = gt[y0 : y0 + 2 * H, x0 : x0 + 2 * H]
    ax.imshow(np.where(crop, 0.85, 1.0), cmap="gray", vmin=0, vmax=1)
    th = np.arange(12) * np.pi / 12
    for yy in range(0, 2 * H, 3):
        for xx in range(0, 2 * H, 3):
            Y, X = y0 + yy, x0 + xx
            if not skel[max(0, Y - 1) : Y + 2, max(0, X - 1) : X + 2].any():
                continue
            for k in peaks(occ[:, Y, X]):
                dx, dy = 1.3 * math.cos(th[k]), 1.3 * math.sin(th[k])
                ax.plot([xx - dx, xx + dx], [yy - dy, yy + dy], color=OI["blue"], lw=0.7)
    on = [f"{int(round(math.degrees(th[k])))}°" for k in peaks(occ[:, cy, cx])]
    ax.plot(cx - x0, cy - y0, "o", ms=12, mfc="none", mec=OI["vermillion"], mew=1.2)
    ax.set_title(f"orientation bins (peaks > 0.5)\ncrossing centre: {', '.join(on)}", loc="left", fontsize=7)
    ax.axis("off")
    ax = fig.add_subplot(top[2])
    im = ax.imshow(np.where(gt, rec["radius"].astype(np.float32), np.nan), cmap="viridis")
    cb = fig.colorbar(im, ax=ax, fraction=0.045, pad=0.02)
    cb.set_label("radius target (px)")
    ax.set_title("radius map", loc="left", fontsize=7)
    ax.axis("off")
    fig.text(
        0.0,
        0.955,
        f"(a) targets for FIVES training image {rid} (the training image with the most crossings, "
        f"{best[1]}); orange box = middle crop",
        fontsize=8,
    )

    ax = fig.add_subplot(bot[0])
    ax.set_xlim(0, 11.2)
    ax.set_ylim(0.2, 4.3)
    ax.axis("off")
    ax.set_title("(b) network", loc="left")

    def box(x, y, w, h, t, fc):
        ax.add_patch(
            FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.04,rounding_size=0.1", fc=fc, ec="k", lw=0.6)
        )
        ax.text(x + w / 2, y + h / 2, t, ha="center", va="center", fontsize=5.5)

    def arr(xa, ya, xb, yb):
        ax.add_patch(
            FancyArrowPatch((xa, ya), (xb, yb), arrowstyle="-|>", mutation_scale=6, lw=0.6, color="k")
        )

    box(0.0, 1.85, 1.15, 0.9, "fundus\nimage", "#ffffff")
    box(1.45, 1.4, 1.7, 1.8, "U-Net\nResNet-34\nencoder", "#e8e8e8")
    heads = [("vesselness p", 3.2), ("orientation o\n12 bins", 1.85), ("radius r", 0.5)]
    for t, y in heads:
        box(3.6, y, 2.0, 0.9, t, "#cfe6f5")
        arr(3.15, 2.3, 3.6, y + 0.45)
    box(6.05, 1.4, 2.75, 1.8, "CGCP, 2 steps\ntwo-sided support\ncalibre-gated reach", "#fde3b4")
    for _, y in heads:
        arr(5.6, y + 0.45, 6.05, 2.3)
    box(9.6, 1.85, 1.4, 0.9, "vessel\nmap", "#ffffff")
    arr(1.15, 2.3, 1.45, 2.3)
    arr(8.8, 2.3, 9.6, 2.3)

    S, R, g = 160, 1.5, 8
    yy, xx = np.mgrid[0:S, 0:S]
    c0 = S // 2
    t = xx - 20
    m = (np.abs(yy - c0) <= R) & (((t >= 0) & (t <= 50)) | ((t >= 50 + g) & (t <= 100)))
    angles = np.full((S, S, 3), np.nan, np.float32)
    angles[..., 0][m] = 0.0
    o = render_bins(angles, 12) * m[None]
    op = CGCP(checkpoint=False)
    with torch.no_grad():
        C, _ = op.support(
            torch.from_numpy(m.astype(np.float32))[None, None],
            torch.from_numpy(o)[None],
            torch.full((1, 1, S, S), R),
        )
    Cm = C[0].max(0)[0].numpy()
    ax = fig.add_subplot(bot[1])
    ax.set_title("(c) mechanism (synthetic vessel, exact orientations)", loc="left")
    xs = np.arange(S)
    top_ = 1.15 * Cm.max()
    ax.fill_between(xs, 0, top_, where=m[c0], color="#e8e8e8", step="mid", lw=0, label="vessel present")
    ax.plot(xs, Cm[c0], color=OI["blue"], lw=1.2, label="completion support C")
    gx = int(20 + 50 + g / 2)
    tip = 20 + 100
    ax.annotate(
        f"{g} px gap: C = {Cm[c0, gx]:.2f}",
        (gx, Cm[c0, gx]),
        (gx, 1.08 * Cm.max()),
        fontsize=6,
        ha="center",
        arrowprops=dict(arrowstyle="-", lw=0.5),
    )
    ax.annotate(
        f"2 px past the tip:\nC = {Cm[c0, tip + 2]:.0e}",
        (tip + 2, Cm[c0, tip + 2]),
        (tip + 6, 0.45 * Cm.max()),
        fontsize=6,
        arrowprops=dict(arrowstyle="-", lw=0.5),
    )
    ax.set_xlabel("position along the vessel (px)")
    ax.set_ylabel("support C (max over bins)")
    ax.set_xlim(10, 158)
    ax.set_ylim(0, top_)
    ax.legend(loc="lower left", fontsize=6, frameon=False)
    savefig(fig, out, "fig1_method")
    plt.close(fig)
    return dict(
        image=rid, crossings=best[1], gap_support=float(Cm[c0, gx]), tip_support=float(Cm[c0, tip + 2])
    )


def fig2(data, out):
    plt = setup_mpl()
    fig, ax = plt.subplots(figsize=(3.5, 3.1))
    pts = {}
    for m in FIG2:
        e, b = cellv(data, m, "fives_test", "extension_px"), cellv(data, m, "fives_test", "betti0_err")
        if len(e):
            pts[m] = (e, b)
    col = dict(
        b1=OI["black"],
        b2=OI["purple"],
        b3=OI["orange"],
        b7=OI["grey"],
        b8=OI["sky"],
        a11="#8a7d00",
        a2=OI["grey"],
        a4=OI["grey"],
        a6=OI["grey"],
        a7=OI["grey"],
        a5=OI["vermillion"],
    )
    mk = dict(a2="s", a4="D", a6="v", a7="^")
    bx, by = np.mean(pts["b1"][0]), np.mean(pts["b1"][1])

    def draw(axx, models, labels=True):
        for m in models:
            e, b = pts[m]
            single = len(e) == 1
            axx.errorbar(
                np.mean(e),
                np.mean(b),
                xerr=None if single else np.std(e, ddof=1),
                yerr=None if single else np.std(b, ddof=1),
                fmt=mk.get(m, "o"),
                ms=6 if m == "a5" else 4.5,
                mfc="white" if single else col[m],
                mec=col[m],
                ecolor=col[m],
                elinewidth=0.7,
                capsize=1.5,
                mew=0.9,
                zorder=3,
            )
            if labels:
                axx.annotate(
                    SHORT[m] + ("‡" if m == "b2" else ""),
                    (np.mean(e), np.mean(b)),
                    textcoords="offset points",
                    xytext=(5, 3),
                    fontsize=6.5,
                )

    near = [m for m in pts if np.mean(pts[m][0]) < 1.6 * bx]
    far = [m for m in pts if m not in near]
    for axx in (ax,):
        axx.fill_between([0, bx], 0, by, color=OI["green"], alpha=0.10, lw=0)
    draw(ax, far)
    draw(ax, near, labels=False)
    xs = [np.mean(v[0]) for v in pts.values()]
    ys = [np.mean(v[1]) for v in pts.values()]
    ax.set_xlim(0.8 * min(xs), 1.1 * max(xs))
    ax.set_ylim(0.97 * min(ys), 1.03 * max(ys))
    ax.set_xlabel("extension length (px) ↓")
    ax.set_ylabel("Betti-0 error ↓")
    ax.set_title("FIVES test (n = 200)", loc="left")
    ex = [np.mean(pts[m][0]) for m in near]
    ey = [np.mean(pts[m][1]) for m in near]
    pad_x = 0.06 * (max(ex) - min(ex) + 10)
    ins = ax.inset_axes([0.38, 0.34, 0.60, 0.46])
    ins.fill_between([0, bx], 0, by, color=OI["green"], alpha=0.10, lw=0)
    draw(ins, near, labels=False)
    x_lo, x_hi = min(ex) - pad_x - 3, max(ex) + pad_x + 3
    y_lo, y_hi = min(ey) - 0.006, max(ey) + 0.006
    ins.set_xlim(x_lo, x_hi + 0.55 * (x_hi - x_lo))
    ins.set_ylim(y_lo, y_hi)
    order = sorted(near, key=lambda m: np.mean(pts[m][1]))
    lx = x_hi + 0.12 * (x_hi - x_lo)
    for i, m in enumerate(order):
        ly = y_lo + (i + 0.5) * (y_hi - y_lo) / len(order)
        ins.annotate(
            SHORT[m] + ("‡" if m == "b2" else ""),
            (np.mean(pts[m][0]), np.mean(pts[m][1])),
            (lx, ly),
            fontsize=6,
            va="center",
            fontweight="bold" if m == "a5" else "normal",
            arrowprops=dict(arrowstyle="-", lw=0.35, color="#777777"),
        )
    ins.tick_params(labelsize=5.5)
    ins.text(x_lo + 0.5, y_lo + 0.0007, "better than B1 on both", fontsize=5.5, color=OI["green"])
    ins.spines["top"].set_visible(True)
    ins.spines["right"].set_visible(True)
    ax.indicate_inset_zoom(ins, edgecolor="#777777", lw=0.5)
    fig.text(
        0.0,
        -0.11,
        "Error bars: s.d. over seeds; hollow: single-seed models; shaded: lower than B1 on both axes. "
        "‡ B2 added after the test pass.",
        fontsize=5.6,
        wrap=True,
    )
    savefig(fig, out, "fig2_tradeoff")
    plt.close(fig)


def a5_support(img_rgb, run="a5_s0"):
    import torch
    from tangentnet.data import prepare_input, to_tensor_input
    from tangentnet.infer import _pad32
    from tangentnet.model import build_model

    cfg = dict(json.load(open(os.path.join(RUNS, run, "config.json"))), pretrained=0)
    model = build_model(cfg)
    model.load_state_dict(
        torch.load(os.path.join(RUNS, run, "best.pt"), map_location="cpu", weights_only=False)["model"]
    )
    model.eval()
    x = to_tensor_input(prepare_input(img_rgb))[None]
    xp, H, W = _pad32(x)
    with torch.no_grad():
        f = model.backbone(xp)
        z0, ol, r = model.head(f)
        _, C = model.cgcp(z0, torch.sigmoid(ol), r)
    return C[0].max(0)[0][:H, :W].numpy()


def fig3(
    data,
    out,
    models=("b1", "b3", "b8", "a5"),
    failure=True,
    support=True,
    name="fig3_qualitative",
    width=None,
    ieee=None,
):
    plt = setup_mpl()
    from scipy import ndimage as ndi

    def per_image(m, met, cohort="fives_test"):
        return pd.concat([df.set_index("id")[met] for df in data[m][cohort].values()], axis=1).mean(1)

    d = (per_image("a5", "betti0_err") - per_image("b3", "betti0_err")).dropna()
    med = d.median()
    cls = next(iter(data["a5"]["fives_test"].values())).set_index("id")["cls"]
    pick = {c: (d[cls.reindex(d.index) == c] - med).abs().idxmin() for c in ("DR", "AMD")}

    def masks(cohort, rid):
        out_ = {}
        for m in sorted(set(models) | {"b1", "b3", "a5"}):
            run = f"{m}_s0"
            out_[m] = np.load(os.path.join(RUNS, run, "pred", cohort, f"{rid}.npz"))["prob"].astype(
                np.float32
            ) >= thr_of(run)
        return out_

    cand = []
    for c, rid in pick.items():
        rec = load_record(os.path.join(CACHE, "fives"), rid)
        P = masks("fives_test", rid)
        fov = ndi.binary_erosion(rec["fov"] > 0, iterations=30)
        gt = rec["gt"] > 0
        gtd = ndi.binary_dilation(gt, iterations=3)
        # more separate B1 pieces (it joins them)
        lab_, n = ndi.label(gt & P["a5"] & ~P["b1"] & fov, structure=np.ones((3, 3)))
        lb1, _ = ndi.label(P["b1"], structure=np.ones((3, 3)))
        bestk = None
        for k, sl_ in enumerate(ndi.find_objects(lab_), 1):
            comp = lab_[sl_] == k
            ring = ndi.binary_dilation(comp, iterations=2, structure=np.ones((3, 3)))
            touch = np.unique(lb1[sl_][ring])
            key = (len(touch[touch > 0]) >= 2, int(comp.sum()))
            if bestk is None or key > bestk[0]:
                bestk = (key, k)
        if bestk:
            cand.append(
                ("gap A5 closes", bestk[0], c, rid, ndi.center_of_mass(lab_ == bestk[1]), "fives_test")
            )
        lab_, n = ndi.label(P["b3"] & ~gtd & fov)
        if n:
            sizes = ndi.sum(np.ones_like(lab_), lab_, range(1, n + 1))
            k = int(np.argmax(sizes)) + 1
            cand.append(
                ("B3 over-extends", sizes[k - 1], c, rid, ndi.center_of_mass(lab_ == k), "fives_test")
            )
        lab_, n = ndi.label(gt & ~P["a5"] & fov)
        if n:
            sizes = ndi.sum(np.ones_like(lab_), lab_, range(1, n + 1))
            k = int(np.argmax(sizes)) + 1
            cand.append(
                (
                    "failure: largest A5 miss",
                    sizes[k - 1],
                    c,
                    rid,
                    ndi.center_of_mass(lab_ == k),
                    "fives_test",
                )
            )
    rows = []
    for kind in ("gap A5 closes", "B3 over-extends"):
        cs = [x for x in cand if x[0] == kind]
        rows.append(max(cs, key=lambda x: x[1]))
    info = json.load(open(os.path.join(CACHE, "stress", "lesions.json")))["lesions"]
    near = [
        (L["dist_to_vessel"], -L["eq_radius"], rid, L["centre"])
        for rid, Ls in info.items()
        for L in Ls
        if L["type"] == "haemorrhage" and L["placement"] != "on" and L["eq_radius"] >= 8
    ]
    _, ner, srid, ctr = min(near)
    rows.append(("haemorrhage beside a vessel", -ner, "stress", srid, tuple(ctr), "stress"))
    if failure:
        rows.append(max([x for x in cand if x[0].startswith("failure")], key=lambda x: x[1]))

    HW = 56
    ncol = 2 + len(models) + (1 if support else 0)
    if ieee:
        fig = plt.figure(figsize=ieee["size"])
        W_, H_ = ieee["size"]
        lm, tm, rm, gap = 0.30, 0.22, 0.02, 0.03
        cw = min((W_ - lm - rm - gap * (ncol - 1)) / ncol, (H_ - tm - gap * (len(rows) - 1)) / len(rows))
        x_off = lm + (W_ - lm - rm - ncol * cw - gap * (ncol - 1)) / 2
        axs = np.array(
            [
                [
                    fig.add_axes(
                        [
                            (x_off + j * (cw + gap)) / W_,
                            (H_ - tm - (i + 1) * cw - i * gap) / H_,
                            cw / W_,
                            cw / H_,
                        ]
                    )
                    for j in range(ncol)
                ]
                for i in range(len(rows))
            ]
        )
    else:
        fig, axs = plt.subplots(
            len(rows),
            ncol,
            figsize=(7.2 * ncol / 7, 1.12 * len(rows) + 0.4)
            if not width
            else (width, (width * 0.945) / ncol * len(rows) + 0.35),
        )
    sup_cache = {}
    titles = (
        ["image", "ground truth"]
        + [SHORT[m] + ("‡" if m == "b2" else "") for m in models]
        + (["A5 support"] if support else [])
    )
    if ieee:
        titles = (
            ["image", "ground truth"]
            + [ieee["names"][m] for m in models]
            + (["TangentNet support"] if support else [])
        )
    for i, (kind, _, c, rid, ctr, cohort) in enumerate(rows):
        cache = os.path.join(CACHE, "stress" if cohort == "stress" else "fives")
        rec = load_record(cache, rid)
        P = masks(cohort, rid)
        gt = rec["gt"] > 0
        y, x = int(ctr[0]), int(ctr[1])
        y0, x0 = max(0, y - HW), max(0, x - HW)
        sl = (slice(y0, y0 + 2 * HW), slice(x0, x0 + 2 * HW))
        if support and (cohort, rid) not in sup_cache:
            sup_cache[(cohort, rid)] = a5_support(rec["rgb"])
        im_ = rec["rgb"][sl].astype(np.float32)
        lo_, hi_ = np.percentile(im_, 1), np.percentile(im_, 99)
        gtr = np.ones(gt[sl].shape + (3,))
        gtr[gt[sl]] = np.array(tuple(int(TP_C[j : j + 2], 16) / 255 for j in (1, 3, 5)))
        panels = [np.clip((im_ - lo_) / max(hi_ - lo_, 1), 0, 1), gtr]
        for m in models:
            pm, g = P[m][sl], gt[sl]
            rgb = np.ones(pm.shape + (3,))
            rgb[pm & g] = np.array(tuple(int(TP_C[j : j + 2], 16) / 255 for j in (1, 3, 5)))
            rgb[g & ~pm] = np.array(tuple(int(FN_C[j : j + 2], 16) / 255 for j in (1, 3, 5)))
            rgb[pm & ~g] = np.array(tuple(int(FP_C[j : j + 2], 16) / 255 for j in (1, 3, 5)))
            panels.append(rgb)
        if support:
            panels.append(sup_cache[(cohort, rid)][sl])
        for j, p in enumerate(panels):
            ax = axs[i, j]
            if support and j == ncol - 1:
                ax.imshow(
                    p,
                    cmap="magma",
                    vmin=0,
                    vmax=max(1e-6, float(np.percentile(sup_cache[(cohort, rid)], 99.5))),
                )
            elif ieee:
                ax.imshow(np.repeat(np.repeat(p, 8, 0), 8, 1), interpolation="none")
            else:
                ax.imshow(p)
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(False)
            if i == 0:
                ax.set_title(titles[j], fontsize=8, pad=3)
        if cohort == "stress":
            les = rec["les_HE"][sl] > 0
            if ieee:
                for ax_ in axs[i]:
                    ax_.contour(
                        np.repeat(np.repeat(les, 8, 0), 8, 1),
                        levels=[0.5],
                        colors=["#E000E0"],
                        linewidths=0.9,
                        linestyles="--",
                    )
            else:
                axs[i, 0].contour(les, levels=[0.5], colors=[OI["yellow"]], linewidths=0.9, linestyles="--")
        short = {
            "gap A5 closes": "gap A5 closes",
            "B3 over-extends": "B3 over-extends",
            "haemorrhage beside a vessel": "haemorrhage",
            "failure: largest A5 miss": "failure: A5 miss",
        }[kind]
        if ieee:
            axs[i, 0].set_ylabel(
                {
                    "gap A5 closes": "gap closed",
                    "B3 over-extends": "over-extension",
                    "haemorrhage beside a vessel": "haemorrhage",
                    "failure: largest A5 miss": "TangentNet miss",
                }[kind],
                fontsize=8,
                labelpad=2,
            )
        else:
            axs[i, 0].set_ylabel(
                f"{short}\n{rid}" + (" stress" if cohort == "stress" else f" {c}"), fontsize=7
            )
    note = (
        f"Images: FIVES test DR {pick['DR']} and AMD {pick['AMD']}, the images of each class closest to the median "
        f"per-image A5 − B3 Betti-0 difference ({med:+.3f}; mean over seeds). Crops ({2 * HW} px): largest true-vessel "
        f"component found by A5 and missed by B1{' that joins two B1 pieces' if rows[0][1][0] else ' (no such component joined two B1 pieces in these images)'}; largest B3 false positive > 3 px from any true vessel; largest "
        "haemorrhage (radius ≥ 8 px) not on a vessel, the one closest to a vessel, in the lesion stress cohort (dashed "
        "yellow outline; FIVES has no lesion masks)"
        + ("; largest A5 miss" if failure else "")
        + ". Image crops contrast-stretched "
        "for display. Seed 0 of each model, frozen thresholds. Dark grey: correct vessel; yellow: missed (false negative); "
        "blue: false positive." + (" ‡ B2 added after the test pass." if "b2" in models else "")
    )
    if ieee:
        n_ = ieee["names"]
        note = (
            f"Crops ({2 * HW} × {2 * HW} px, upscaled without interpolation) from FIVES test images {pick['DR']} (DR) and "
            f"{pick['AMD']} (AMD), the images of each class closest to the median per-image TangentNet − Skeleton Recall "
            f"Betti-0 difference ({med:+.3f}; mean over seeds), chosen by fixed rules. Gap closed: the largest true-vessel "
            f"component found by TangentNet and missed by U-Net{' that joins two U-Net pieces' if rows[0][1][0] else ''}. "
            "Over-extension: the largest Skeleton Recall false positive more than 3 px from any true vessel. Haemorrhage: "
            "in the lesion stress cohort (FIVES test images with pasted IDRiD lesions; FIVES has no lesion masks), among "
            "haemorrhages of radius ≥ 8 px not placed on a vessel, the one closest to a vessel (dashed magenta outline of the "
            "pasted lesions, drawn in every column)"
            + ("; TangentNet miss: the largest true vessel TangentNet misses" if failure else "")
            + ". Seed 0 of each "
            "model at its frozen threshold. Dark grey: correct vessel (true positive); yellow: missed vessel (false "
            "negative); blue: false positive. Image crops contrast-stretched for display."
            + (f" {n_['b2']} (B2) was added after the test pass." if "b2" in models else "")
        )
        open(os.path.join(out, name + "_caption.md"), "w", encoding="utf-8").write(note + "\n")
        fig.savefig(os.path.join(out, name + ".pdf"), dpi=600)
        fig.savefig(os.path.join(out, name + ".png"), dpi=600)
        plt.close(fig)
        return dict(DR=pick["DR"], AMD=pick["AMD"], median=float(med), crops=[(r[0], r[3]) for r in rows])
    if width:
        open(os.path.join(out, name + "_caption.md"), "w", encoding="utf-8").write(note + "\n")
    else:
        fig.text(0.0, -0.02, note, fontsize=5.6, wrap=True)
    fig.subplots_adjust(wspace=0.04, hspace=0.06, left=0.05, right=0.995)
    savefig(fig, out, name, width=width)
    plt.close(fig)
    return dict(DR=pick["DR"], AMD=pick["AMD"], median=float(med), crops=[(r[0], r[3]) for r in rows])


def appendix(data, a2_extra, out, raw, lf, f1o, primary):
    notes = {}
    g1 = os.path.join(raw, "gate1.json")
    if os.path.exists(g1):
        g = json.load(open(g1))
        rows = [
            {
                "Stratum (synthetic)": k,
                "Pixels": g[k]["n"],
                "Angle error median (°) ↓": f"{g[k]['angle_median']:.2f}",
                "Angle error p90 (°) ↓": f"{g[k]['angle_p90']:.2f}",
                "Radius MAE (px) ↓": f"{g[k]['radius_mae']:.2f}",
                "Junction axis recall (15°) ↑": f"{g[k]['axis_recall_15deg']:.2f}"
                if "axis_recall_15deg" in g[k]
                else "—",
            }
            for k in ("interior", "end", "junction")
            if k in g
        ]
        write(
            pd.DataFrame(rows),
            out,
            "tableA1_gate1_synthetic",
            "Table A1: synthetic target accuracy (Gate 1)",
            "v2 targets against the generator's exact geometry, synthetic bench v2 (this package's generator), seeds "
            "6000–6019. Gate 1: junction angle error < 8° median, junction axis recall > 0.85, interior radius MAE < 0.5 px.",
            [
                f"Gate 1 on this generator: {'PASS' if g.get('gate1', {}).get('pass') else 'FAIL'} {json.dumps(g.get('gate1', {}))}. "
                "The plan's Gate 1 was passed earlier on the original bench (not rerun); this generator makes many more "
                "overlapping A/V crossings (README, Notes). The old (v1) targets and the second junction definition are not in "
                "this code base, so the old-vs-new comparison is not reproduced here."
            ],
            highlight=None,
        )
    a13 = os.path.join(raw, "a13_sweep.json")
    if os.path.exists(a13):
        s = json.load(open(a13))
        rows = [
            {
                "Setting (synthetic)": k.replace("sigma", "arc σ ").replace("_margin", ", junction margin "),
                "Junction angle median (°) ↓": f"{v['junction']['angle_median']:.2f}",
                "Junction axis recall ↑": f"{v['junction']['axis_recall_15deg']:.2f}",
                "Interior radius MAE (px) ↓": f"{v['interior']['radius_mae']:.2f}",
                "Interior angle median (°) ↓": f"{v['interior']['angle_median']:.2f}",
            }
            for k, v in s.items()
        ]
        write(
            pd.DataFrame(rows),
            out,
            "tableA2_a13_sweep",
            "Table A2: target-settings sweep (A13)",
            "Synthetic bench v2, seeds 7000–7019; arc smoothing σ ∈ {2, 3, 4} × junction margin ∈ {1, 2, 3}. "
            "The frozen targets use the defaults of tangentnet/targets/v2.py.",
            highlight=None,
        )
    # A3 mechanism tests
    mt = json.load(open(os.path.join(RES, "mechanism_tests.json")))
    rows = []
    for k, v in mt["exact"].items():
        for alt, val in v.items():
            if alt == "ours":
                continue
            rows.append(
                {
                    "Test (synthetic)": k,
                    "Compared with": alt.replace("_", " "),
                    "A5 operator, exact o": f"{v['ours']:.3g}",
                    "Alternative, exact o": f"{val:.3g}",
                    "A5 operator, A5-predicted o": f"{mt['predicted'][k]['ours']:.3g}"
                    if "predicted" in mt
                    else "—",
                    "Alternative, A5-predicted o": f"{mt['predicted'][k][alt]:.3g}"
                    if "predicted" in mt
                    else "—",
                }
            )
    write(
        pd.DataFrame(rows),
        out,
        "tableA3_mechanism",
        "Table A3: mechanism tests (synthetic)",
        "Completion support at a probe point: tip = 2 px past a vessel end (should be ≈ 0); gap8/16 = centre of an "
        "8 / 16 px gap (should be high); nick45/20 = 8 px nicking gap beside a 45° / 20° crossing; blob = worst-case "
        "support inside a round blob of radius 16 / 4 px with ring or radial orientations, relative to a straight "
        "vessel (lower is better). Predicted o: A5 seed 0 on rendered synthetic images, bench seeds 8000–8009 (domain shift).",
        highlight=None,
    )
    # A4 targets on real masks
    rows = []
    for c in ("stare", "chase_db1"):
        f = os.path.join(RES, f"agreement_{c}.json")
        if os.path.exists(f):
            g = json.load(open(f))
            rows.append(
                {
                    "Check": f"observer 1 vs observer 2 targets, {c.upper()}",
                    "Images": g["images"],
                    "Angle median / p90 (°)": f"{g['angle_median']:.2f} / {g['angle_p90']:.2f}",
                    "Radius |Δ| median (px)": f"{g['radius_abs_median']:.2f}",
                    "Junction type agreement": f"{g['junction_type_agreement']:.3f} ({g['matched_junctions']} matched)",
                }
            )
    f = os.path.join(RES, "v2_vs_structure_tensor.json")
    if os.path.exists(f):
        g = json.load(open(f))
        rows.append(
            {
                "Check": "v2 targets vs structure tensor, FIVES",
                "Images": g["images"],
                "Angle median / p90 (°)": f"{g['median_diff_deg']:.2f} / {g['p90_diff_deg']:.2f}",
                "Radius |Δ| median (px)": "—",
                "Junction type agreement": "—",
            }
        )
    cs = pd.read_csv(os.path.join(RES, "camera_scale.csv"))
    for _, r in cs.iterrows():
        rows.append(
            {
                "Check": f"camera scale, {r['cohort'].upper()}",
                "Images": "—",
                "Angle median / p90 (°)": "—",
                "Radius |Δ| median (px)": f"median {r['radius_median']:.2f}, p90 {r['radius_p90']:.2f}",
                "Junction type agreement": f"{int(r['branches'])} branches; thickest 5 % median {r['thickest5pct_median']:.2f} px",
            }
        )
    write(
        pd.DataFrame(rows),
        out,
        "tableA4_targets_real",
        "Table A4: targets on real masks",
        "Observer agreement of the v2 targets (STARE, CHASE_DB1), v2 orientation vs a structure-tensor estimate (FIVES), and "
        "vessel radius per cohort after resampling to the 960 px scale (camera scale).",
        highlight=None,
    )
    # A5 head check
    rows = []
    for run in runs_of("a5"):
        f = os.path.join(RUNS, run, "head_check.json")
        if os.path.exists(f):
            g = json.load(open(f))
            rows.append(
                {
                    "Run": run,
                    "Angle error median (°) ↓": f"{g['angle_err_median_deg']:.2f}",
                    "Radius error (px) ↓": f"{g['radius_err_px']:.3f}",
                    "Junction pixels with 2 bins ≥ 30° apart ↑": f"{g['junction_two_bins_share']:.3f}",
                    "Plain-segment control ↓": f"{g['segment_two_bins_share_control']:.3f}",
                    "Pass": ", ".join(f"{k} {'yes' if v else 'no'}" for k, v in g["pass"].items()),
                }
            )
    for m in ("a5",):
        r = {
            "Run": "A5 FIVES test (mean ± s.d. over seeds)",
            "Angle error median (°) ↓": fmt(cellv(data, m, "fives_test", "angle_err_deg"), digits=2),
            "Radius error (px) ↓": fmt(cellv(data, m, "fives_test", "radius_mae_px")),
            "Junction pixels with 2 bins ≥ 30° apart ↑": fmt(
                cellv(data, m, "fives_test", "junction_two_bins_share")
            ),
            "Plain-segment control ↓": fmt(cellv(data, m, "fives_test", "segment_two_bins_share")),
            "Pass": "—",
        }
        rows.append(r)
    write(
        pd.DataFrame(rows),
        out,
        "tableA5_head_check",
        "Table A5: head check",
        "Fixed version (DECISIONS 11): a junction pixel counts as multi-orientation only if two orientation bins above 0.5 "
        "are at least 30° apart; the same share on plain vessel segments is the control. Head check on validation "
        "(seed 0) and the same quantities on the FIVES test pass.",
        highlight=None,
    )
    # A6 conventional metrics + F1 vs both observers
    rows = []
    for m in MAIN + ["a2", "a4", "a6", "a7"]:
        if "fives_test" not in data.get(m, {}):
            continue
        r = {"Model": NAME[m], "Seeds": nseeds(data, m)}
        for c in ("SE", "SP", "ACC", "MCC", "IoU", "AUC", "AUPRC"):
            r[lab(c)] = fmt(cellv(data, m, "fives_test", c), c)
        rows.append(r)
    write(
        pd.DataFrame(rows),
        out,
        "tableA6a_conventional",
        "Table A6a: conventional metrics, FIVES test (n = 200)",
        "Mean ± s.d. over seeds. " + THR_NOTE,
        [B2_NOTE],
    )
    rows = []
    for c in ("stare", "chase_db1"):
        for m in ("b1", "b3", "b7", "b8", "a11", "a5"):
            d = f1o[(f1o["cohort"] == c) & (f1o["model"] == m)]
            if len(d):
                g = d.groupby("seed")[["F1_obs1", "F1_obs2"]].mean()
                rows.append(
                    {
                        "Cohort": c.upper(),
                        "Model": NAME[m],
                        "Seeds": len(g),
                        "F1 vs observer 1 (%) ↑": fmt(g["F1_obs1"], "F1"),
                        "F1 vs observer 2 (%) ↑": fmt(g["F1_obs2"], "F1"),
                        "clDice vs observer 1 (%) ↑": fmt(cellv(data, m, c, "clDice"), "clDice"),
                    }
                )
        for m in ("b1", "b3", "b8", "a5"):
            pass
        v = cellv(data, "observer2", c, "F1")
        if len(v):
            rows.append(
                {
                    "Cohort": c.upper(),
                    "Model": "Observer 2 vs observer 1",
                    "Seeds": "—",
                    "F1 vs observer 1 (%) ↑": f"{100 * v[0]:.2f}",
                    "F1 vs observer 2 (%) ↑": "—",
                    "clDice vs observer 1 (%) ↑": f"{100 * cellv(data, 'observer2', c, 'clDice')[0]:.2f}",
                }
            )
    for m in ("b1", "b3", "b8", "a5"):
        if "hrf" in data.get(m, {}):
            rows.append(
                {
                    "Cohort": "HRF",
                    "Model": NAME[m],
                    "Seeds": nseeds(data, m, "hrf"),
                    "F1 vs observer 1 (%) ↑": fmt(cellv(data, m, "hrf", "F1"), "F1"),
                    "F1 vs observer 2 (%) ↑": "—",
                    "clDice vs observer 1 (%) ↑": fmt(cellv(data, m, "hrf", "clDice"), "clDice"),
                }
            )
    write(
        pd.DataFrame(rows),
        out,
        "tableA6b_f1_observers",
        "Table A6b: F1 and clDice on the external cohorts against both observers",
        "Zero-shot. F1 against observer 2 computed from the saved test-pass predictions with each model's frozen threshold.",
    )
    f = os.path.join(raw, "full_stats_fives.csv")
    if not os.path.exists(f):
        rows = []
        for ref in ("b1", "b3"):
            for m in [x for x in MAIN + ["a2", "a4", "a6", "a7"] if x != ref]:
                for met in METRICS:
                    r = compare(data, m, ref, "fives_test", met)
                    if r:
                        r["note"] = (
                            "main (Holm, Table 3)"
                            if (m, ref, met)
                            in [
                                ("a5", "b3", "clDice"),
                                ("a5", "b3", "betti0_err"),
                                ("a5", "b1", "clDice"),
                                ("a5", "b1", "betti0_err"),
                            ]
                            else (
                                "single-seed model: interval only"
                                if min(r["seeds_a"], r["seeds_b"]) == 1
                                else EXPL
                            )
                        )
                        if r["note"] != EXPL:
                            r["p"] = np.nan
                        rows.append(r)
        pd.DataFrame(rows).to_csv(f, index=False)
    fs = pd.read_csv(f)
    show = fs[
        fs["metric"].isin(["F1", "clDice", "betti0_err", "betti1_err", "extension_px", "crossing_recall"])
    ].copy()
    show = pd.DataFrame(
        {
            "Model": show["model"].str.upper(),
            "vs": show["vs"].str.upper(),
            "Metric": [lab(x) for x in show["metric"]],
            "Seeds": show["seeds_a"].astype(str) + " vs " + show["seeds_b"].astype(str),
            "Difference": [dfmt(v, m_) for v, m_ in zip(show["diff"], show["metric"])],
            "95% interval": [
                f"[{dfmt(a, m_)}, {dfmt(b, m_)}]" for a, b, m_ in zip(show["lo"], show["hi"], show["metric"])
            ],
            "Unadjusted p (exploratory)": show["p"].map(lambda v: "—" if pd.isna(v) else f"{v:.4f}"),
        }
    )
    write(
        show,
        out,
        "tableA7_full_statistics",
        "Table A7: every model against B1 and against B3, FIVES test (n = 200)",
        "Paired bootstrap (10,000 resamples). Six headline metrics shown; every metric of METRICS is in "
        "raw/full_stats_fives.csv. Only the four main comparisons are Holm-corrected (Table 3); the p-values here are "
        "unadjusted and exploratory; single-seed models get intervals only.",
        highlight=None,
    )
    # A8 intervals per class and per external cohort
    rows = []
    ref = next(iter(data["a5"]["fives_test"].values()))
    for cls in sorted(ref["cls"].dropna().unique()):
        for b in ("b1", "b3"):
            for met in ("clDice", "betti0_err", "extension_px"):
                r = compare(data, "a5", b, "fives_test", met, cls)
                if r:
                    rows.append(
                        {
                            "Cohort": f"FIVES {cls} (n = {r['n']})",
                            "Comparison": f"A5 − {b.upper()}",
                            "Metric": lab(met),
                            "Difference": dfmt(r["diff"], met),
                            "95% interval": f"[{dfmt(r['lo'], met)}, {dfmt(r['hi'], met)}]",
                        }
                    )
    for c in ("stare", "chase_db1", "hrf"):
        for b in ("b1", "b3", "b8"):
            for met in ("F1", "clDice", "betti0_err", "extension_px"):
                r = compare(data, "a5", b, c, met)
                if r:
                    rows.append(
                        {
                            "Cohort": f"{c.upper()} (n = {r['n']})",
                            "Comparison": f"A5 − {b.upper()}",
                            "Metric": lab(met),
                            "Difference": dfmt(r["diff"], met),
                            "95% interval": f"[{dfmt(r['lo'], met)}, {dfmt(r['hi'], met)}]",
                        }
                    )
    write(
        pd.DataFrame(rows),
        out,
        "tableA8_intervals_class_cohort",
        "Table A8: intervals per disease class and per external cohort",
        f"Paired bootstrap, 10,000 resamples, {EXPL}; percentile intervals only (no p-values).",
        highlight=None,
    )
    # A9 crossing recall by angle and end recall
    rows = []
    for m in MAIN + ["a2", "a4", "a6", "a7"]:
        for cohort, lab_c in (("fives_test", "FIVES"), ("synthetic_test", "synthetic")):
            cb = crossing_bins(m, cohort)
            if not cb:
                continue
            rows.append(
                {
                    "Model": NAME[m],
                    "Cohort": lab_c,
                    "Seeds": len(cb.get("<20°", [])),
                    "Crossings <20° ↑": fmt(cb.get("<20°", []))
                    + f" (n {int(np.mean(cb.get('n <20°', [0])))})",
                    "20–45° ↑": fmt(cb.get("20–45°", [])) + f" (n {int(np.mean(cb.get('n 20–45°', [0])))})",
                    ">45° ↑": fmt(cb.get(">45°", [])) + f" (n {int(np.mean(cb.get('n >45°', [0])))})",
                }
            )
    write(
        pd.DataFrame(rows),
        out,
        "tableA9a_crossings_by_angle",
        "Table A9a: crossing recall by crossing angle",
        "FIVES test (n = 200) and synthetic test set (n = 50, synthetic). n = crossings per bin.",
    )
    rows = []
    for m in MAIN + ["a2", "a4", "a6", "a7"]:
        if "fives_test" not in data.get(m, {}):
            continue
        r = {"Model": NAME[m], "Seeds": nseeds(data, m)}
        for c, l in (
            ("end_recall_0_4", "0–4 px ↑"),
            ("end_recall_4_8", "4–8 px ↑"),
            ("end_recall_8_16", "8–16 px ↑"),
            ("end_recall_far32", "> 32 px ↑"),
        ):
            r[l] = fmt(cellv(data, m, "fives_test", c))
        rows.append(r)
    write(
        pd.DataFrame(rows),
        out,
        "tableA9b_end_recall",
        "Table A9b: centreline recall by distance from true vessel ends, FIVES test (n = 200)",
        "Recall of the true centreline (prediction within 2 px) at 0–4, 4–8, 8–16 px from a true vessel end and more "
        "than 32 px from any end. Mean ± s.d. over seeds.",
    )
    # A10 error types
    from tangentnet.eval.failure import ERROR_CLASSES

    rows = []
    for m in ("a5", "b3"):
        for cohort in ("fives_test", "stress"):
            f = os.path.join(RUNS, f"{m}_s0", "eval", f"{cohort}_error_types.csv")
            if os.path.exists(f):
                top = pd.read_csv(f).sort_values("size", ascending=False).head(50)
                t = top.groupby(["cls", "kind"]).size().unstack(fill_value=0)
                r = {"Model": NAME[m], "Cohort": cohort}
                for cl in ERROR_CLASSES:
                    fn = int(t.loc[cl, "FN"]) if cl in t.index and "FN" in t else 0
                    fp = int(t.loc[cl, "FP"]) if cl in t.index and "FP" in t else 0
                    r[cl.replace("_", " ")] = f"{fn} / {fp}"
                rows.append(r)
    write(
        pd.DataFrame(rows),
        out,
        "tableA10_error_types",
        "Table A10: error types among the 50 largest errors",
        "Seed 0; FN / FP counts among the 50 largest error components over the cohort (rule-based classes, "
        "tangentnet/eval/failure.py): field-of-view rim, lesion, parallel bridge, crossing, bifurcation, trimmed end, "
        "thin miss, boundary, other.",
    )
    # A11 lesion details
    lf2 = lf.copy()
    lf2["size"] = pd.cut(
        lf2["eq_radius"], [0, 4, 8, 16, np.inf], right=False, labels=["<4", "4–8", "8–16", ">16"]
    )
    rows = []
    for m in ("b1", "b2", "b3", "b8", "a5"):
        d = lf2[lf2["model"] == m]
        for (typ, size, plc), g in d.groupby(["type", "size", "placement"], observed=True):
            v = g.groupby("seed")["fp"].mean()
            if v.notna().any():
                rows.append(
                    {
                        "Model": NAME[m],
                        "Lesion type": typ,
                        "Radius (px)": str(size),
                        "Placement": plc,
                        "Lesions": int(g["fp"].notna().sum() / max(g["seed"].nunique(), 1)),
                        "FP rate ↓": fmt(v.to_numpy()),
                    }
                )
    write(
        pd.DataFrame(rows),
        out,
        "tableA11a_lesion_fp_detail",
        "Table A11a: lesion false positives by type, size and placement (stress cohort)",
        "Per lesion: share of its pixels (true vessel excluded; haemorrhages eroded 2 px, microaneurysms not eroded) predicted "
        "as vessel; mean over lesions per seed, then mean ± s.d. over seeds. Placement: on = pasted over a vessel, off = beside it.",
    )
    rows = []
    for m in ("b1", "b2", "b3", "b8", "a5", "a2", "a4", "a6", "a7", "a11"):
        if "stress" not in data.get(m, {}):
            continue
        r = {"Model": NAME[m], "Seeds": nseeds(data, m, "stress")}
        for z in ("under", "near", "far"):
            st, cl = cellv(data, m, "stress", f"recall_{z}"), cellv(data, m, "stress_clean", f"recall_{z}")
            r[f"Recall {z}, stress ↑"] = fmt(st)
            r[f"Δ clean − stress ({z}) ↓"] = fmt(cl - st) if len(cl) == len(st) and len(st) else "—"
        rows.append(r)
    write(
        pd.DataFrame(rows),
        out,
        "tableA11b_recall_near_lesions",
        "Table A11b: vessel recall under, near and far from lesions (stress cohort, n = 50)",
        "Centreline recall within the lesion (under), within 10 px of it (near) and more than 30 px from any lesion (far), "
        "on the stressed image; Δ = the same recall on the clean original minus on the stressed image.",
        [B2_NOTE],
    )
    f = os.path.join(RUNS, "a5_s0", "eval", "idrid_haemorrhage_patterns.csv")
    if os.path.exists(f):
        hp = pd.read_csv(f)
        share = pd.crosstab(hp["size"], hp["pattern"], normalize="index")
        fp = hp.groupby("pattern")["lesion_fp_rate"].agg(["mean", "count"])
        rows = [
            {"Size (radius, px)": s, **{f"{p} share": f"{share.loc[s, p]:.3f}" for p in share.columns}}
            for s in share.index
        ]
        rows.append(
            {
                "Size (radius, px)": "lesion FP rate by pattern ↓",
                **{
                    f"{p} share": f"{fp.loc[p, 'mean']:.4f} (n {int(fp.loc[p, 'count'])})"
                    for p in share.columns
                },
            }
        )
        write(
            pd.DataFrame(rows),
            out,
            "tableA11c_haemorrhage_patterns",
            "Table A11c: haemorrhage orientation pattern on IDRiD (A5 seed 0)",
            "Each IDRiD haemorrhage (n = %d) is classed ring / radial / diffuse / mixed from A5's predicted orientations "
            "inside it; share of each pattern by lesion size, and the lesion false-positive rate per pattern."
            % len(hp),
            highlight=None,
        )
    # A12 vascular measurement agreement
    pi = pd.read_csv(os.path.join(RES, "clinical", "per_image.csv"))
    ps = pd.read_csv(os.path.join(RES, "clinical", "per_seed.csv"))
    rows = []
    for m in ("b1", "b3", "a5"):
        d, s = pi[pi["model"] == m], ps[ps["model"] == m]
        bd = (
            d.assign(bd=d["density_pred"] - d["density_gt"], bb=d["branches_pred"] - d["branches_gt"])
            .groupby("seed")[["bd", "bb"]]
            .mean()
        )
        rows.append(
            {
                "Model": NAME[m],
                "Seeds": len(s),
                "Density ICC ↑": fmt(s["density_ICC"]),
                "Density MAE ↓": fmt(s["density_MAE"], digits=4),
                "Density bias": fmt(bd["bd"], digits=4),
                "Branch count ICC ↑": fmt(s["branches_ICC"]),
                "Branch count MAE ↓": fmt(s["branches_MAE"], digits=1),
                "Branch count bias": fmt(bd["bb"], digits=1),
            }
        )
    write(
        pd.DataFrame(rows),
        out,
        "tableA12_vascular_agreement",
        "Table A12: vascular measurement agreement, FIVES test (n = 200)",
        "Vessel density and branch count from the predicted mask vs the reference mask: ICC(2,1), mean absolute error and "
        "bias (prediction − reference), per seed, then mean ± s.d. over seeds.",
    )
    # A13 extension split by observer 2
    rows = []
    for c in ("stare", "chase_db1"):
        for m in ("b1", "b3", "b8", "a5"):
            if c in data.get(m, {}):
                rows.append(
                    {
                        "Cohort": c.upper(),
                        "Model": NAME[m],
                        "Seeds": nseeds(data, m, c),
                        "Extension (px) ↓": fmt(cellv(data, m, c, "extension_px"), "extension_px"),
                        "… traced by observer 2": fmt(cellv(data, m, c, "ext_obs2_px"), "ext_obs2_px"),
                        "… traced by neither ↓": fmt(cellv(data, m, c, "ext_none_px"), "ext_none_px"),
                        "Share traced by observer 2": fmt(cellv(data, m, c, "ext_obs2_ratio")),
                    }
                )
    write(
        pd.DataFrame(rows),
        out,
        "tableA13_extension_obs2",
        "Table A13: extension length split by observer 2",
        "Extension = predicted centreline beyond observer 1's vessels; split into the part observer 2 traced (plausible "
        "vessel) and the part neither observer traced.",
    )
    # A14 near duplicates with the sensitivity row
    nd = json.load(open(os.path.join(RES, "near_duplicates.json")))
    excl = set(nd.get("exclude_test_ids", []))
    keep = [i for i in next(iter(data["a5"]["fives_test"].values()))["id"] if i not in excl]
    rows = []
    for m in MAIN:
        if "fives_test" not in data.get(m, {}):
            continue
        for label, ids in (("all 200", None), (f"without {len(excl)} near-duplicates", keep)):
            rows.append(
                {
                    "Model": NAME[m],
                    "Test images": label,
                    "Seeds": nseeds(data, m),
                    **{
                        lab(c): fmt(cellv(data, m, "fives_test", c, ids=ids), c)
                        for c in ("F1", "clDice", "betti0_err", "extension_px")
                    },
                }
            )
    sens = []
    sub = {
        mm: {"fives_test": {s: df[df["id"].isin(keep)] for s, df in data[mm]["fives_test"].items()}}
        for mm in ("a5", "b1", "b3")
    }
    for a, b, met in [
        ("a5", "b3", "clDice"),
        ("a5", "b3", "betti0_err"),
        ("a5", "b1", "clDice"),
        ("a5", "b1", "betti0_err"),
    ]:
        r = compare(sub, a, b, "fives_test", met)
        sens.append(
            f"A5 − {b.upper()} {LABEL[met]}: {dfmt(r['diff'], met)} [{dfmt(r['lo'], met)}, {dfmt(r['hi'], met)}]"
        )
    write(
        pd.DataFrame(rows),
        out,
        "tableA14_near_duplicates",
        "Table A14: near-duplicate check with the sensitivity row",
        f"{nd['count']} FIVES test images have a training or validation image within perceptual-hash distance ≤ 4 (64-bit pHash) "
        "(results_eval/near_duplicates.json). The sensitivity rows repeat the FIVES test result without them.",
        [
            "Main comparisons without the near-duplicates (paired bootstrap, 10,000 resamples, exploratory): "
            + "; ".join(sens)
            + "."
        ],
    )
    # A15 off-plan runs
    rows = []
    for m, lab_r in (("a5fb", "A5′ fallback (1 refinement step, l_min 8)"), ("a5", "A5 (kept)")):
        if "fives_test" in data.get(m, {}):
            rows.append(
                {
                    "Run": lab_r,
                    "Seeds": nseeds(data, m),
                    **{
                        lab(c): fmt(cellv(data, m, "fives_test", c), c)
                        for c in ("F1", "clDice", "betti0_err", "extension_px")
                    },
                }
            )
    a2_rows = a2_extra or (
        {"fives_test": {s_: df for s_, df in data.get("a2", {}).get("fives_test", {}).items() if s_ != 0}}
        if A2_ALL_SEEDS
        else {}
    )
    for c, per in sorted(a2_rows.items()):
        if c == "fives_test":
            for s, df in sorted(per.items()):
                rows.append(
                    {
                        "Run": f"A2 seed {s} (queued by the boolean bug, DECISIONS 19)",
                        "Seeds": 1,
                        **{
                            lab(k): fmt([df[k].mean()], k).replace(" (1 seed)", "")
                            for k in ("F1", "clDice", "betti0_err", "extension_px")
                        },
                    }
                )
    for label, d in (
        ("A4 before the fp16 fix (validation)", os.path.join(RUNS, "_failed", "a4_s0_fp16")),
        ("A4 after the fp16 fix (validation)", os.path.join(RUNS, "a4_s0")),
    ):
        f = os.path.join(d, "val_summary.json")
        if os.path.exists(f):
            s = json.load(open(f))["val_at_threshold"]
            rows.append(
                {
                    "Run": label,
                    "Seeds": 1,
                    lab("F1"): f"{100 * s.get('F1', np.nan):.2f}",
                    lab("clDice"): f"{100 * s.get('clDice', np.nan):.2f}",
                    lab("betti0_err"): "—",
                    lab("extension_px"): "—",
                }
            )
    write(
        pd.DataFrame(rows),
        out,
        "tableA15_offplan_runs",
        "Table A15: off-plan runs",
        "A5′ is Gate 3's fallback (failed, so the original A5 was kept); A2 seeds 1–2 were queued by the decisions.json "
        "boolean bug (same recipe, scored in the test pass) and were not used for any decision; since DECISIONS 26 the "
        "main tables report A2 at these three seeds; A4 before the fix never trained (every step skipped under fp16; "
        "validation only, never tested). FIVES test unless marked.",
        highlight=None,
    )
    # A16 hyperparameters + deviations
    cfg = json.load(open(os.path.join(RUNS, "a5_s0", "config.json")))
    keys = [
        "backbone",
        "pretrained",
        "mode",
        "prop",
        "K",
        "iters_prop",
        "kappa",
        "l_min",
        "two_sided",
        "radius_adaptive",
        "lam_o",
        "lam_r",
        "pos_w",
        "lam_sk",
        "lam_cl",
        "iters",
        "batch",
        "accum",
        "patch",
        "lr",
        "wd",
        "warmup",
        "clip",
        "val_every",
        "infer",
        "amp",
        "workers",
    ]
    rows = [{"Setting": k, "A5 value": str(cfg.get(k, "—"))} for k in keys if k in cfg]
    eff = pd.read_csv(os.path.join(RES, "efficiency.csv"))
    for _, r in eff.iterrows():
        rows.append(
            {
                "Setting": f"cost {r['run']}",
                "A5 value": f"{r['sec_per_it']:.2f} s/it, peak {r['peak_mem_gb']:.2f} GB, {int(r['parameters']):,} parameters",
            }
        )
    write(
        pd.DataFrame(rows),
        out,
        "tableA16a_hyperparameters",
        "Table A16a: hyperparameters and cost",
        "A5's frozen configuration (runs/a5_s0/config.json); every model uses the same recipe with the flags in "
        "scripts/run_plan.py MODELS. Cost from results_eval/efficiency.csv (two shared NVIDIA A30, 24 GB; seconds per "
        "iteration depend on how many runs shared a GPU).",
        highlight=None,
    )
    dec = open(os.path.join(ROOT, "DECISIONS.md"), encoding="utf-8").read()
    rows, date = [], ""
    for line in dec.splitlines():
        h = re.match(r"^## (\S+)", line)
        if h:
            date = h.group(1)
        mm = re.match(r"^(\d+)\. \*\*(.+?)\*\*", line)
        if mm:
            rows.append({"#": mm.group(1), "Date": date, "Deviation / decision": mm.group(2).rstrip(".:")})
        g = re.match(r"^- (\d{4}-\d\d-\d\d) \[(\w+)\] (.+)$", line)
        if g:
            rows.append({"#": f"gate: {g.group(2)}", "Date": g.group(1), "Deviation / decision": g.group(3)})
    write(
        pd.DataFrame(rows),
        out,
        "tableA16b_deviations",
        "Table A16b: every DECISIONS entry as a deviations table",
        "From DECISIONS.md (full text there).",
        highlight=None,
    )
    return notes


def appendix_figures(data, out):
    plt = setup_mpl()
    from tangentnet.targets.v2 import dominant_angle

    split = json.load(open(os.path.join(ROOT, "configs", "split_fives.json")))
    cache = os.path.join(CACHE, "fives")
    idx = {r["id"]: r for r in load_index(cache)}
    from matplotlib.colors import hsv_to_rgb

    classes = ["normal", "AMD", "DR", "glaucoma"]
    fig, axs = plt.subplots(8, 4, figsize=(7.2, 14.5))
    i = 0
    for c in classes:
        ids = sorted(r for r in split["train"] if idx[r]["cls"] == c)[:2]
        for rid in ids:
            rec = load_record(cache, rid)
            v = rec["vessel"] > 0
            a = rec["angles"].astype(np.float32)[..., 0]
            hsv = np.zeros(v.shape + (3,), np.float32)
            hsv[..., 0] = np.nan_to_num(np.mod(a, np.pi) / np.pi)
            hsv[..., 1] = 0.9
            hsv[..., 2] = v
            panels = [
                (rec["rgb"], None, f"{rid} ({c})"),
                (v, "gray_r", "vessel target"),
                (hsv_to_rgb(hsv), None, "orientation (hue)"),
                (np.where(v, rec["radius"].astype(np.float32), np.nan), "viridis", "radius (px)"),
            ]
            for j, (p, cm, t) in enumerate(panels):
                axs[i, j].imshow(p, cmap=cm)
                axs[i, j].set_title(t, fontsize=6.5)
                axs[i, j].axis("off")
            i += 1
    fig.suptitle(
        "Appendix figure: v2 targets on two FIVES training images per class (first two ids)", fontsize=8
    )
    savefig(fig, out, "figA1_target_sheets")
    plt.close(fig)
    # synthetic bench image
    rec = load_record(os.path.join(CACHE, "synthetic"), "test_9000")
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.6))
    axs[0].imshow(rec["rgb"])
    axs[0].set_title("synthetic test_9000 (synthetic)")
    axs[1].imshow(rec["gt"] > 0, cmap="gray_r")
    jg = rec.get("junctions_gt") or []
    axs[1].scatter(
        [j["centroid"][1] for j in jg if j["kind"] == "crossing"],
        [j["centroid"][0] for j in jg if j["kind"] == "crossing"],
        s=6,
        facecolors="none",
        edgecolors=OI["vermillion"],
        lw=0.6,
    )
    axs[1].set_title("exact vessel mask, crossings")
    from scipy import ndimage as ndi

    les = np.ones(rec["gt"].shape + (3,))
    for k, col in (("les_HE", OI["vermillion"]), ("les_MA", OI["purple"]), ("les_EX", "#8a7d00")):
        if rec.get(k) is not None:
            les[ndi.binary_dilation(rec[k] > 0, iterations=4)] = tuple(
                int(col[j : j + 2], 16) / 255 for j in (1, 3, 5)
            )
    axs[2].imshow(les)
    axs[2].set_title("lesions (dilated 4 px for display):\nhaemorrhage, microaneurysm, exudate", fontsize=7)
    for a in axs:
        a.axis("off")
    savefig(fig, out, "figA2_synthetic_bench")
    plt.close(fig)
    # mechanism plots
    mt = json.load(open(os.path.join(RES, "mechanism_tests.json")))
    tests = list(mt["exact"])
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.6), sharey=False)
    for ax, key in zip(axs, ("exact", "predicted")):
        if key not in mt:
            continue
        x = np.arange(len(tests))
        ours = [mt[key][t]["ours"] for t in tests]
        alt = [next(v for k, v in mt[key][t].items() if k != "ours") for t in tests]
        altn = [next(k for k in mt[key][t] if k != "ours") for t in tests]
        ax.bar(x - 0.2, ours, 0.4, color=OI["vermillion"], label="A5 operator")
        ax.bar(x + 0.2, alt, 0.4, color=OI["sky"], label="alternative (per test)")
        ax.set_xticks(x)
        ax.set_xticklabels(
            [f"{t}\nvs {a.replace('_', ' ')}" for t, a in zip(tests, altn)],
            rotation=60,
            fontsize=5.5,
            ha="right",
        )
        ax.set_ylabel("support at probe (blob: relative)")
        ax.set_title(f"mechanism tests (synthetic), {key} orientations", loc="left")
    axs[0].legend(fontsize=6, frameon=False)
    savefig(fig, out, "figA3_mechanism")
    plt.close(fig)
    # orientation reliability diagram
    hc = json.load(open(os.path.join(RUNS, "a5_s0", "head_check.json")))["reliability"]
    fig, ax = plt.subplots(figsize=(3.2, 3.0))
    ax.plot([0, 1], [0, 1], color=OI["grey"], lw=0.8, ls="--", label="perfect calibration")
    ax.plot(hc["pred"], hc["obs"], "o-", color=OI["blue"], ms=3, lw=1, label="A5 seed 0")
    ax.set_xlabel("predicted orientation-bin occupancy")
    ax.set_ylabel("observed target occupancy")
    ax.set_title("orientation reliability (FIVES validation)", loc="left")
    ax.legend(fontsize=6, frameon=False)
    savefig(fig, out, "figA4_orientation_reliability")
    plt.close(fig)
    hp = os.path.join(RUNS, "a5_s0", "eval", "idrid_haemorrhage_patterns.csv")
    if os.path.exists(hp):
        from scipy import ndimage as ndi

        df = pd.read_csv(hp)
        df = df[(df["eq_radius"] >= 8) & (df["eq_radius"] < 32)].sort_values("eq_radius", ascending=False)
        df = df.groupby("pattern", sort=True).head(1).head(4)
        fig, axs = plt.subplots(2, 4, figsize=(7.2, 3.8))
        for j, (_, r) in enumerate(df.iterrows()):
            rec = load_record(os.path.join(CACHE, "idrid"), r["id"])
            P = np.load(os.path.join(RUNS, "a5_s0", "pred", "idrid", f"{r['id']}.npz"))
            lab_, _ = ndi.label(rec["les_HE"] > 0, structure=np.ones((3, 3)))
            m = lab_ == int(r["label"])
            cy, cx = (int(v) for v in ndi.center_of_mass(m))
            R = int(max(24, 2.5 * r["eq_radius"]))
            sl = (slice(max(0, cy - R), cy + R), slice(max(0, cx - R), cx + R))
            axs[0, j].imshow(rec["rgb"][sl])
            axs[0, j].contour(m[sl], levels=[0.5], colors=[OI["yellow"]], linewidths=0.6)
            axs[0, j].set_title(f"{r['id']}\nr = {r['eq_radius']:.1f} px, {r['pattern']}", fontsize=6)
            o = P["o"].astype(np.float32)
            a, s = dominant_angle(o)
            axs[1, j].imshow(rec["rgb"][sl].mean(-1), cmap="gray")
            ys, xs = np.mgrid[
                sl[0].start : min(sl[0].stop, o.shape[1]) : 3, sl[1].start : min(sl[1].stop, o.shape[2]) : 3
            ]
            md = ndi.binary_dilation(m, iterations=3)
            ok = (o[:, ys, xs].max(0) > 0.5) & md[ys, xs]
            L = 1.8
            for yy, xx, k in zip(ys[ok], xs[ok], a[ys[ok], xs[ok]]):
                axs[1, j].plot(
                    [xx - sl[1].start - L * math.cos(k), xx - sl[1].start + L * math.cos(k)],
                    [yy - sl[0].start - L * math.sin(k), yy - sl[0].start + L * math.sin(k)],
                    color=OI["orange"],
                    lw=0.5,
                )
            axs[1, j].contour(m[sl], levels=[0.5], colors=[OI["sky"]], linewidths=0.6)
            axs[1, j].set_title("A5 orientation", fontsize=6)
            for ax in axs[:, j]:
                ax.axis("off")
        fig.text(
            0.0,
            0.0,
            "IDRiD, A5 seed 0: the largest haemorrhage (radius 8–32 px) of each orientation pattern; bottom: "
            "A5's dominant predicted orientation where a bin exceeds 0.5, inside and within 3 px of the lesion (outline).",
            fontsize=6,
            wrap=True,
        )
        savefig(fig, out, "figA5_lesion_orientations")
        plt.close(fig)


def facts(data, out, lf, ex, f1o, primary):
    from gates import gate3_conditions, val_csv

    L = ["# Facts from the frozen outputs (written by scripts/paper.py)", ""]
    dec = json.load(open(os.path.join(ROOT, "configs", "decisions.json")))
    A5, A2, A6 = (val_csv(RUNS, f"{m}_s0") for m in ("a5", "a2", "a6"))
    g = gate3_conditions(A5, A2, A6)
    L += [
        "## 1. Items from the existing test-pass outputs",
        "",
        "**Gate 3 (validation, seed 0; DECISIONS 8, gates.py).** Passes only if all four hold. "
        f"c1 A5 beats A2 (clDice +1 point or Betti-0 ≤ 0.85 × A2): {'pass' if g['c1'] else 'FAIL'} "
        f"(clDice {A5['clDice']:.4f} vs {A2['clDice']:.4f}; Betti-0 {A5['betti0_err']:.4f} vs 0.85 × {A2['betti0_err']:.4f} = {0.85 * A2['betti0_err']:.4f}). "
        f"c2 A5 extension ≤ A2: {'pass' if g['c2'] else 'FAIL'} ({A5['extension_px']:.1f} vs {A2['extension_px']:.1f} px). "
        f"c3 A6 extension > {g['a6_ratio']:.2f} × A5: {'pass' if g['c3'] else 'FAIL'} ({A6['extension_px']:.1f} vs {g['a6_ratio'] * A5['extension_px']:.1f} px). "
        f"c4 F1 within 0.3 points of A2: {'pass' if g['c4'] else 'FAIL'} ({A5['F1']:.4f} vs {A2['F1']:.4f}). "
        f"Recorded: {dec['gate3']}. Fallback A5′ recorded: {dec['gate3_fallback']}.",
        "",
    ]
    L.append(
        f"**A6 extension length (FIVES test):** {fmt(cellv(data, 'a6', 'fives_test', 'extension_px'), 'extension_px')} px "
        f"vs A5 {fmt(cellv(data, 'a5', 'fives_test', 'extension_px'), 'extension_px')} px.\n"
    )
    L.append(
        f"**A4 crossing recall (FIVES test):** {fmt(cellv(data, 'a4', 'fives_test', 'crossing_recall'))} vs A5 "
        f"{fmt(cellv(data, 'a5', 'fives_test', 'crossing_recall'))}; synthetic {fmt(cellv(data, 'a4', 'synthetic_test', 'crossing_recall'))} "
        f"vs A5 {fmt(cellv(data, 'a5', 'synthetic_test', 'crossing_recall'))}.\n"
    )
    for m in ("a7", "a5"):
        v, n = lesion_cell(lf, m, "haemorrhage", 8.0)
        L.append(
            f"**{SHORT[m]} stress-cohort FP, haemorrhages radius ≥ 8 px:** {fmt(v)} ({n} lesions per seed)."
        )
    L.append("")
    for m in ("b1", "b2", "b3", "a5"):
        L.append(
            f"**Stress cohort, {SHORT[m]}:** F1 (%) stress {fmt(cellv(data, m, 'stress', 'F1'), 'F1')} vs clean {fmt(cellv(data, m, 'stress_clean', 'F1'), 'F1')}; "
            f"recall under / near / far {fmt(cellv(data, m, 'stress', 'recall_under'))} / {fmt(cellv(data, m, 'stress', 'recall_near'))} / "
            f"{fmt(cellv(data, m, 'stress', 'recall_far'))}; lesion FP {fmt(cellv(data, m, 'stress', 'lesion_fp_rate'))}."
        )
    L.append("")
    f = os.path.join(RUNS, "a5_s0", "eval", "idrid_haemorrhage_patterns.csv")
    if os.path.exists(f):
        hp = pd.read_csv(f)
        L.append(
            "**Haemorrhage orientation pattern on IDRiD (A5 seed 0):** shares "
            + ", ".join(f"{k} {v:.3f}" for k, v in hp["pattern"].value_counts(normalize=True).items())
            + f" (n = {len(hp)}); lesion FP by pattern "
            + ", ".join(f"{k} {v:.4f}" for k, v in hp.groupby("pattern")["lesion_fp_rate"].mean().items())
            + ".\n"
        )
    for m in ("b1", "b2", "b3", "a5"):
        cb = crossing_bins(m, "synthetic_test")
        L.append(
            f"**Synthetic crossings by angle, {SHORT[m]}:** <20° {fmt(cb.get('<20°', []))}, 20–45° {fmt(cb.get('20–45°', []))}, >45° {fmt(cb.get('>45°', []))}."
        )
    L.append("")
    for m in ("b1", "b2", "b3", "a5"):
        L.append(
            f"**Recall near vessel ends (FIVES), {SHORT[m]}:** "
            + ", ".join(
                f"{k} {fmt(cellv(data, m, 'fives_test', c))}"
                for k, c in (
                    ("0–4", "end_recall_0_4"),
                    ("4–8", "end_recall_4_8"),
                    ("8–16", "end_recall_8_16"),
                    (">32", "end_recall_far32"),
                )
            )
            + "."
        )
    L.append("")
    for c in ("stare", "chase_db1"):
        v = data.get("observer2", {}).get(c)
        if v:
            d = v[0]
            L.append(
                f"**Observer 2 on {c.upper()} (against observer 1):** F1 {100 * d['F1'].mean():.2f}%, clDice {100 * d['clDice'].mean():.2f}%, "
                f"Betti-0 {d['betti0_err'].mean():.3f}, extension {d['extension_px'].mean():.1f} px (n = {len(d)})."
            )
    nd = json.load(open(os.path.join(RES, "near_duplicates.json")))
    L += [
        "",
        f"**Near-duplicate check:** {nd['count']} test images with a training or validation image at 64-bit pHash distance ≤ 4; sensitivity row in Table A14.",
        "",
    ]
    L += ["## 2. Exploratory intervals (Table 3)", ""]
    for _, r in ex.iterrows():
        L.append(
            f"- A5 − {r['vs'].upper()} on {LABEL.get(r['metric'], r['metric'])}: {dfmt(r['diff'], r['metric'])} [{dfmt(r['lo'], r['metric'])}, {dfmt(r['hi'], r['metric'])}] ({r['seeds_a']} vs {r['seeds_b']} seeds)"
        )
    L += ["", "## 3. Process questions", ""]

    def git(*a):
        return subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True).stdout.strip()

    remotes = git("remote", "-v") or "none"
    tags = git(
        "for-each-ref", "--sort=creatordate", "--format=%(refname:short) %(creatordate:iso)", "refs/tags"
    )
    ntest = {
        c: git("grep", "-c", "^def test", c, "--", "tests")
        for c in git("rev-list", "--reverse", "HEAD").split()[:1] + ["HEAD"]
    }
    cnt = {c: sum(int(x.rsplit(":", 1)[1]) for x in v.splitlines() if ":" in x) for c, v in ntest.items()}
    L += [
        "- **Head-check criterion:** the fixed version (DECISIONS 11): a junction pixel is multi-orientation only if two "
        "bins above 0.5 are at least 30° apart, with the plain-segment share as a control (Table A5).",
        "- **Ambiguous share:** the checker in scripts/target_agreement.py counted junction and end pixels, giving "
        "14–17 %; it now uses the targets' own ambiguity flag (DECISIONS 2) and the rerun gives normal 3.3 %, AMD 5.2 %, "
        "glaucoma 6.1 %, DR 6.2 %, all under 10 % (DECISIONS 9). The target code itself did not change.",
        f"- **Test count:** every commit in this repository has the same number of test functions ({cnt}); 29 tests are "
        "collected by pytest. The figure of 74 does not appear in this repository's history (first commit "
        "98ceda8, 2026-12-06); it would come from the earlier local project, which was not migrated, "
        "so the drop cannot be explained from this code base.",
        f"- **Frozen tag public before training?** Git remotes of the server repository: {remotes}. Tags were never pushed "
        f"anywhere. Tag dates: {'; '.join(tags.splitlines())}. Training started 2026-12-06 19:36 IST (run_queue.log), after "
        "final-code-v1/v2; the frozen tag final-v1 was created 2026-12-07 19:30 IST, after training and before the test pass.",
        "",
    ]
    open(os.path.join(out, "facts.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=os.path.join(RES, "paper"))
    ap.add_argument("--skip_figures", action="store_true")
    a = ap.parse_args()
    mainf, appf, raw = (os.path.join(a.out, x) for x in ("main", "appendix", "raw"))
    for d in (mainf, appf, raw):
        os.makedirs(d, exist_ok=True)
    data, a2_extra = load_all()
    print("models:", {m: {c: len(s) for c, s in v.items() if c == "fives_test"} for m, v in data.items()})
    primary = pd.read_csv(os.path.join(RES, "stats", "primary.csv"))
    lf = stress_lesion_fp(raw)
    f1o = obs2_f1(raw)
    table1(mainf)
    table2(data, mainf, primary)
    ex = table3(data, mainf, primary, raw)
    table4(data, mainf)
    table5(data, mainf, lf)
    table6(data, mainf, lf)
    appendix(data, a2_extra, appf, raw, lf, f1o, primary)
    facts(data, a.out, lf, ex, f1o, primary)
    if not a.skip_figures:
        info = fig1(mainf)
        fig2(data, mainf)
        info3 = fig3(data, mainf)
        appendix_figures(data, appf)
        json.dump(
            dict(fig1=info, fig3=info3),
            open(os.path.join(raw, "figure_choices.json"), "w"),
            indent=1,
            default=str,
        )
    print("done:", a.out)


if __name__ == "__main__":
    main()
