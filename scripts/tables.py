from __future__ import annotations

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

NAMES = dict(
    b1="B1 U-Net",
    b2="B2 U-Net + clDice",
    b3="B3 U-Net + Skeleton Recall",
    b7="B7 FR-UNet",
    b8="B8 B1 + gap closing",
    a2="A2 heads, no propagation",
    a4="A4 single tangent",
    a5="A5 TangentNet",
    a6="A6 one-sided",
    a7="A7 fixed reach",
    a11="A11 A5 + Skeleton Recall",
    a5orig="A5 (before fallback)",
    observer2="Observer 2",
)
LOWER = {"betti0_err", "betti1_err", "extension_px", "lesion_fp_rate"}
LABEL = dict(
    F1="F1",
    AUPRC="AUPRC",
    clDice="clDice",
    betti0_err="Betti-0 err",
    betti1_err="Betti-1 err",
    extension_px="Extension (px)",
    crossing_recall="Crossing recall",
    bifurcation_recall="Bifurcation recall",
    lesion_fp_rate="Lesion FP rate",
    recall_near="Recall near lesions",
    junction_F1="Junction F1",
)


def main_seeds(data):
    p = os.path.join(ROOT, "configs", "decisions.json")
    extra = json.load(open(p)).get("extra_seeds", {}) if os.path.exists(p) else {}
    removed = {}
    if extra.get("a2") is not True:
        for cohort, per in data.get("a2", {}).items():
            for s in [s for s in per if s != 0]:
                removed.setdefault(cohort, {})[s] = per.pop(s)
    return data, removed


def load(runs):
    out = {}
    for d in sorted(glob.glob(os.path.join(runs, "*_s*"))):
        m = re.match(r"(.+)_s(\d+)$", os.path.basename(d))
        if not m:
            continue
        for f in glob.glob(os.path.join(d, "eval", "*.csv")):
            c = os.path.basename(f)[:-4]
            if c.endswith(("_crossings", "_zones", "_error_types", "_patterns")):
                continue
            out.setdefault(m.group(1), {}).setdefault(c, {})[int(m.group(2))] = pd.read_csv(f)
    return out


def cell(per_seed, metric, cls=None, digits=3):
    vals = []
    for df in per_seed.values():
        if metric not in df:
            return "", np.nan, np.nan, 0
        d = df if cls is None else df[df["cls"] == cls]
        vals.append(d[metric].mean())
    vals = np.array(vals, float)
    m = np.nanmean(vals)
    sd = np.nanstd(vals, ddof=1) if len(vals) > 1 else np.nan
    if np.isnan(m):
        return "", m, sd, len(vals)
    dg = 1 if metric == "extension_px" else digits
    txt = f"{m:.{dg}f} ± {sd:.{dg}f}" if len(vals) > 1 else f"{m:.{dg}f} (1 seed)"
    return txt, m, sd, len(vals)


def write(df, out, name, title, note=""):
    df.to_csv(os.path.join(out, f"{name}.csv"), index=False)
    md = [f"### {title}", ""]
    md.append("| " + " | ".join(df.columns) + " |")
    md.append("|" + "---|" * len(df.columns))
    for _, r in df.iterrows():
        md.append("| " + " | ".join(str(v) for v in r.values) + " |")
    if note:
        md += ["", note]
    open(os.path.join(out, f"{name}.md"), "w", encoding="utf-8").write("\n".join(md) + "\n")
    tex = [
        "\\begin{tabular}{" + "l" * len(df.columns) + "}",
        "\\toprule",
        " & ".join(str(c) for c in df.columns) + " \\\\",
        "\\midrule",
    ]
    for _, r in df.iterrows():
        tex.append(
            " & ".join(
                str(v).replace("±", "$\\pm$").replace("_", "\\_").replace("%", "\\%") for v in r.values
            )
            + " \\\\"
        )
    tex += ["\\bottomrule", "\\end{tabular}"]
    open(os.path.join(out, f"{name}.tex"), "w", encoding="utf-8").write("\n".join(tex) + "\n")
    print("\n".join(md), "\n")


def model_table(data, models, cohort, metrics, extra_cols=None, cls=None):
    rows = []
    for m in models:
        if cohort not in data.get(m, {}):
            continue
        r = {"Model": NAMES.get(m, m)}
        if extra_cols:
            r.update(extra_cols(m, data[m][cohort]))
        for met in metrics:
            r[LABEL.get(met, met) + (" ↓" if met in LOWER else "")] = cell(data[m][cohort], met, cls)[0]
        rows.append(r)
    return pd.DataFrame(rows)


def table1(out):
    rows = []
    roles = [
        ("fives", "FIVES", "Train / decisions / main test", "1 consensus mask"),
        ("stare", "STARE", "External, zero-shot", "2 observers"),
        ("chase_db1", "CHASE_DB1", "External, zero-shot (children)", "2 observers"),
        ("hrf", "HRF", "External, zero-shot", "1 observer"),
        ("stress", "Lesion stress cohort", "Lesion robustness", "FIVES masks + pasted IDRiD lesions"),
        ("idrid", "IDRiD", "Lesion false positives", "lesion masks eroded 2 px"),
        ("synthetic", "Synthetic test set", "Crossings by angle, mechanisms", "exact geometry"),
        ("drive", "DRIVE test", "External, zero-shot", "2 observers"),
        ("rite", "RITE", "Junction types", "A/V labels"),
    ]
    split = (
        json.load(open(os.path.join(ROOT, "configs", "split_fives.json")))
        if os.path.exists(os.path.join(ROOT, "configs", "split_fives.json"))
        else None
    )
    for key, name, role, ref in roles:
        idx = os.path.join(ROOT, "cache", key, "index.json")
        if not os.path.exists(idx):
            n = "not available"
        else:
            items = json.load(open(idx))
            if key == "fives" and split:
                n = f"{len(split['train'])} / {len(split['val'])} / {len(split['test'])}"
            elif key in ("drive", "rite", "synthetic"):
                n = str(sum(1 for r in items if r.get("split") == "test"))
            else:
                n = str(len(items))
        rows.append(dict(Cohort=name, Images=n, Reference=ref, Role=role))
    write(pd.DataFrame(rows), out, "table1_datasets", "Table 1: datasets and roles")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", default=os.path.join(ROOT, "runs"))
    ap.add_argument("--stats", default=os.path.join(ROOT, "results_eval", "stats"))
    ap.add_argument("--observer2", default=os.path.join(ROOT, "results_eval", "observer2", "eval"))
    ap.add_argument("--out", default=os.path.join(ROOT, "results_eval", "paper"))
    ap.add_argument("--no_figures", action="store_true")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    data = load(a.runs)
    for f in glob.glob(os.path.join(a.observer2, "*.csv")):
        data.setdefault("observer2", {})[os.path.basename(f)[:-4]] = {0: pd.read_csv(f)}

    data, a2_extra = main_seeds(data)
    rows = []
    for c in sorted(a2_extra):
        for s, df in sorted(a2_extra[c].items()):
            r = {"Cohort": c, "Seed": s}
            for met in [
                "F1",
                "AUPRC",
                "clDice",
                "betti0_err",
                "betti1_err",
                "crossing_recall",
                "extension_px",
            ]:
                if met in df:
                    r[LABEL.get(met, met)] = f"{df[met].mean():.{1 if met == 'extension_px' else 3}f}"
            rows.append(r)
    if rows:
        write(
            pd.DataFrame(rows),
            a.out,
            "appendix_a2_extra_seeds",
            "Appendix: A2 seeds 1-2 (unplanned extra runs)",
            "Queued by the decisions.json boolean bug (DECISIONS 19); not used for any decision or main-table comparison.",
        )

    table1(a.out)

    main_cols = ["F1", "AUPRC", "clDice", "betti0_err", "betti1_err", "extension_px"]
    t2 = model_table(data, ["b1", "b2", "b3", "b7", "b8", "a5", "a11"], "fives_test", main_cols)
    note = "mean ± s.d. over seeds (per-seed mean over the 200 test images)."
    pf = os.path.join(a.stats, "primary.csv")
    if os.path.exists(pf) and len(t2):
        pr = pd.read_csv(pf)
        marks = [
            f"A5 vs {r.vs.upper()} on {r.metric}: {r['diff']:+.4f} [{r.lo:+.4f}, {r.hi:+.4f}], Holm p = {r.p_holm:.4f}"
            + (" †" if r.get("holm_significant") else "")
            for _, r in pr.iterrows()
            if "p_holm" in pr
        ]
        note += (
            " Primary comparisons (paired bootstrap, 10,000 resamples; † significant after Holm): "
            + "; ".join(marks)
        )
    write(t2, a.out, "table2_fives", "Table 2: FIVES test", note)

    rows = []
    for m in ("b1", "b3", "a5"):
        if "fives_test" not in data.get(m, {}):
            continue
        ref = next(iter(data[m]["fives_test"].values()))
        for c in sorted(ref["cls"].dropna().unique()):
            rows.append(
                {
                    "Model": NAMES[m],
                    "Class": c,
                    "clDice": cell(data[m]["fives_test"], "clDice", c)[0],
                    "Betti-0 err ↓": cell(data[m]["fives_test"], "betti0_err", c)[0],
                }
            )
    write(
        pd.DataFrame(rows), a.out, "table3_classes", "Table 3: FIVES test by disease class (50 images each)"
    )

    rows = []
    for cohort, label in (
        ("stare", "STARE"),
        ("chase_db1", "CHASE_DB1"),
        ("hrf", "HRF"),
        ("drive_test", "DRIVE test"),
        ("rite", "RITE"),
    ):
        for m in ("b1", "b3", "b7", "b8", "a5", "a11", "observer2"):
            if cohort in data.get(m, {}):
                r = {"Cohort": label, "Model": NAMES[m]}
                for met in ("F1", "clDice", "betti0_err", "extension_px"):
                    r[LABEL[met] + (" ↓" if met in LOWER else "")] = cell(data[m][cohort], met)[0]
                rows.append(r)
    write(
        pd.DataFrame(rows),
        a.out,
        "table4_external",
        "Table 4: external cohorts (zero-shot), against observer 1, with observer 2 as a reference row",
        "Small cohorts (STARE, CHASE_DB1, DRIVE): percentile bootstrap intervals only, see results_eval/stats/secondary.csv.",
    )

    rows = []
    for m in ("b1", "b3", "a4", "a5"):
        r = {"Model": NAMES[m]}
        for cohort, met, lab in (
            ("fives_test", "crossing_recall", "Crossing recall, FIVES"),
            ("synthetic_test", "crossing_recall", "Crossing recall, synthetic"),
            ("idrid", "lesion_fp_rate", "Lesion FP rate, IDRiD ↓"),
            ("stress", "F1", "F1, stress cohort"),
            ("stress_clean", "F1", "F1, clean pairs"),
        ):
            r[lab] = cell(data[m][cohort], met)[0] if cohort in data.get(m, {}) else ""
        if any(v for k, v in r.items() if k != "Model"):
            rows.append(r)
    write(
        pd.DataFrame(rows),
        a.out,
        "table5_cross_les",
        "Table 5: crossings and lesions",
        "Recall under / near / far from lesions (clean minus stress): runs/<run>/eval/stress_zones.csv (scripts/analyze.py zones).",
    )

    seeds_col = lambda m, per: {"Seeds": len(per)}  # noqa: E731
    t6 = model_table(
        data,
        ["a5", "a2", "a4", "a6", "a7", "a11", "a5orig"],
        "fives_test",
        ["clDice", "betti0_err", "betti1_err", "crossing_recall", "extension_px"],
        seeds_col,
    )
    write(
        t6,
        a.out,
        "table6_ablations",
        "Table 6: ablations on FIVES test",
        "Single-seed ablations against A5: intervals only (A5's seeds resampled), results_eval/stats/secondary.csv.",
    )

    if not a.no_figures:
        figures(data, a)


def figures(data, a):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from tangentnet.data import load_record

    cache = os.path.join(ROOT, "cache", "fives")
    split = os.path.join(ROOT, "configs", "split_fives.json")
    if os.path.exists(split) and os.path.exists(os.path.join(cache, "index.json")):
        rid = sorted(json.load(open(split))["train"])[0]
        rec = load_record(cache, rid)
        v = rec["vessel"] > 0
        ang = rec["angles"].astype(np.float32)[..., 0]
        hsv = np.zeros(v.shape + (3,), np.float32)
        hsv[..., 0] = np.nan_to_num(np.mod(ang, np.pi) / np.pi)
        hsv[..., 1] = 1
        hsv[..., 2] = v
        from matplotlib.colors import hsv_to_rgb

        fig, ax = plt.subplots(1, 4, figsize=(16, 4.4))
        ax[0].imshow(rec["rgb"])
        ax[0].set_title(f"FIVES {rid}")
        ax[1].imshow(hsv_to_rgb(hsv))
        ax[1].set_title("orientation target (hue = angle)")
        ax[2].imshow(np.where(v, rec["radius"].astype(np.float32), np.nan), cmap="viridis")
        ax[2].set_title("radius target (px)")
        ax[3].imshow(v, cmap="gray")
        for j in rec.get("junctions", []) if isinstance(rec.get("junctions"), list) else []:
            ax[3].plot(
                j["centroid"][1], j["centroid"][0], "o", ms=4, color="r" if j["kind"] == "crossing" else "c"
            )
        ax[3].set_title("mask; junctions (red crossing, cyan bifurcation)")
        for x in ax:
            x.axis("off")
        fig.text(
            0.5,
            0.01,
            "Network: image → U-Net ResNet-34 (32 ch) → field head (p, 12 orientation bins, radius) → "
            "CGCP refinement × 2 → vessel map",
            ha="center",
            fontsize=11,
        )
        fig.tight_layout(rect=(0, 0.05, 1, 1))
        fig.savefig(os.path.join(a.out, "fig1_targets.png"), dpi=150)
        plt.close(fig)
    if all("fives_test" in data.get(m, {}) and 0 in data[m]["fives_test"] for m in ("a5", "b1")):
        A = data["a5"]["fives_test"][0].set_index("id")["clDice"]
        B = data["b1"]["fives_test"][0].set_index("id")["clDice"]
        g = (A - B).dropna().sort_values()
        picks = [
            ("largest gain", g.index[-1]),
            ("median", g.index[len(g) // 2]),
            ("largest loss (failure)", g.index[0]),
        ]
        fig, ax = plt.subplots(3, 4, figsize=(16, 12))
        for i, (lab, rid) in enumerate(picks):
            rec = load_record(cache, rid)
            ax[i, 0].imshow(rec["rgb"])
            ax[i, 0].set_title(f"{rid}: {lab} ({g[rid]:+.3f} clDice)")
            ax[i, 1].imshow(rec["gt"] > 0, cmap="gray")
            ax[i, 1].set_title("ground truth")
            for k, m in ((2, "b1"), (3, "a5")):
                f = os.path.join(a.runs, f"{m}_s0", "pred", "fives_test", f"{rid}.npz")
                thr = json.load(open(os.path.join(a.runs, f"{m}_s0", "threshold.json")))["threshold"]
                if os.path.exists(f):
                    ax[i, k].imshow(np.load(f)["prob"].astype(np.float32) >= thr, cmap="gray")
                ax[i, k].set_title(NAMES[m])
        for x in ax.ravel():
            x.axis("off")
        fig.text(
            0.5,
            0.005,
            "Rule: FIVES test, seed 0; images with the largest, median and smallest A5 − B1 clDice difference.",
            ha="center",
        )
        fig.tight_layout(rect=(0, 0.02, 1, 1))
        fig.savefig(os.path.join(a.out, "fig2_cases.png"), dpi=120)
        plt.close(fig)
    # Figure 3: clDice vs extension length, one point per model
    pts = []
    for m, per in data.items():
        if "fives_test" in per and m != "observer2":
            _, c, cs, _ = cell(per["fives_test"], "clDice")
            _, e, es, _ = cell(per["fives_test"], "extension_px")
            pts.append((m, c, cs, e, es))
    if pts:
        fig, ax = plt.subplots(figsize=(6.5, 5))
        for m, c, cs, e, es in pts:
            ax.errorbar(
                e, c, xerr=None if np.isnan(es) else es, yerr=None if np.isnan(cs) else cs, fmt="o", capsize=3
            )
            ax.annotate(m.upper(), (e, c), textcoords="offset points", xytext=(5, 4))
        ax.set_xlabel("extension length (px, lower = less false growth)")
        ax.set_ylabel("clDice")
        ax.set_title("FIVES test: connectivity vs false growth")
        fig.tight_layout()
        fig.savefig(os.path.join(a.out, "fig3_cldice_ext.png"), dpi=150)
        plt.close(fig)
    print(f"figures in {a.out}")


if __name__ == "__main__":
    main()
