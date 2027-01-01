"""Paper figures in IEEE format."""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import supplement
import paper
from paper import OI, TP_C

COL1, COL2 = 3.5, 7.16
NAMES = dict(
    b1="U-Net",
    b2="clDice",
    b3="Skeleton Recall",
    b8="Gap closing",
    a5="TangentNet",
    b7="FR-UNet",
    a2="Heads only",
    a4="Single orientation",
    a11="TangentNet + Skeleton Recall",
    a6="One-sided support",
    a7="Fixed reach",
)
COL = dict(b1=OI["black"], b2=OI["purple"], b3=OI["orange"], b8=OI["sky"], a5=OI["vermillion"])
GREY = "#808080"
AFTER = "exploratory, computed after the test pass"
KEY = (
    "Dark grey: correct vessel (true positive); yellow: missed vessel (false negative); blue: false positive "
    "(colour-blind safe)."
)


def style():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "font.size": 8,
            "axes.labelsize": 8,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "legend.fontsize": 8,
            "axes.titlesize": 8,
            "font.family": "serif",
            "font.serif": ["STIXGeneral"],
            "mathtext.fontset": "stix",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "axes.spines.top": True,
            "axes.spines.right": True,
            "axes.linewidth": 0.5,
            "xtick.major.width": 0.5,
            "ytick.major.width": 0.5,
            "xtick.direction": "in",
            "ytick.direction": "in",
            "xtick.top": False,
            "ytick.right": False,
            "lines.linewidth": 0.8,
            "legend.frameon": True,
            "legend.fancybox": False,
            "legend.edgecolor": "0.6",
            "legend.framealpha": 1.0,
            "patch.linewidth": 0.5,
            "savefig.dpi": 600,
        }
    )
    return plt


def out_dir():
    o = os.path.join(supplement.OUT, "ieee")
    os.makedirs(o, exist_ok=True)
    return o


def save(fig, name, caption, size):
    o = out_dir()
    w, h = fig.get_size_inches()
    assert abs(w - size[0]) < 1e-6 and abs(h - size[1]) < 1e-6, (name, w, h)
    fig.savefig(os.path.join(o, name + ".pdf"))
    fig.savefig(os.path.join(o, name + ".png"), dpi=600)
    open(os.path.join(o, name + "_caption.md"), "w", encoding="utf-8").write(caption.strip() + "\n")
    import matplotlib.pyplot as plt

    plt.close(fig)
    print("wrote", name, f"{w:.2f} x {h:.2f} in")


def letter(ax, s, x=-0.2):
    ax.set_title(s, loc="left", x=x, fontsize=9, fontweight="bold", pad=2)


def support_curve():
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
    return np.arange(S), Cm[c0], m[c0], int(20 + 50 + g / 2), 120, g


def draw_1a(ax):
    xs, C, present, gx, tip, g = support_curve()
    top = 1.32 * C.max()
    ax.fill_between(xs, 0, top, where=present, color="#e6e6e6", step="mid", lw=0, label="vessel present")
    ax.plot(xs, C, color=OI["blue"], lw=0.9, label="support C")
    ax.annotate(
        f"{g} px gap: C = {C[gx]:.2f}",
        (gx, C[gx]),
        (gx, 1.12 * C.max()),
        ha="center",
        va="bottom",
        arrowprops=dict(arrowstyle="-", lw=0.6),
    )
    ax.annotate(
        "2 px past tip:\nC ≈ 0",
        (tip + 2, C[tip + 2]),
        (tip + 8, 0.42 * C.max()),
        ha="left",
        va="bottom",
        arrowprops=dict(arrowstyle="-", lw=0.6),
    )
    ax.set_xlim(10, 178)
    ax.set_ylim(0, top)
    ax.set_yticks([0, 0.5, 1.0])
    ax.set_xlabel("position along vessel (px)", labelpad=1)
    ax.set_ylabel("completion\nsupport C", linespacing=1.0)
    return C[gx]


def tradeoff_points(data):
    pts = {}
    for m in ("b1", "b2", "b3", "b8", "a5", "b7", "a2", "a4", "a11"):
        per = data.get(m, {}).get("fives_test", {})
        if per:
            pts[m] = (
                np.array([df["extension_px"].mean() for df in per.values()]),
                np.array([df["betti0_err"].mean() for df in per.values()]),
            )
    return pts


def draw_1b(ax, data, sweepdf, ylim=(0.21, 0.275)):
    from matplotlib.lines import Line2D

    pts = tradeoff_points(data)
    sm = (
        sweepdf.groupby(["model", "threshold", "seed"])[["betti0_err", "extension_px"]]
        .mean()
        .groupby(["model", "threshold"])
        .mean()
        .reset_index()
    )
    for m, g in sm.groupby("model"):
        g = g.sort_values("threshold")
        ax.plot(g["extension_px"], g["betti0_err"], "-", color=COL[m], lw=0.8, alpha=0.55, zorder=1)
        if m == "a5":
            for t, off, ha in ((0.3, (3, -1), "left"), (0.9, (-3, 2), "right")):
                gg = g[np.isclose(g["threshold"], t)]
                ax.plot(gg["extension_px"], gg["betti0_err"], ".", color=COL[m], ms=3.5, zorder=2)
                ax.annotate(
                    f"{t:.1f}",
                    (gg["extension_px"].iloc[0], gg["betti0_err"].iloc[0]),
                    xytext=off,
                    textcoords="offset points",
                    ha=ha,
                    va="center",
                    color=COL[m],
                )
    grey_mk = dict(a2="s", a4="D", a11="X")
    handles = []
    for m, (e, b) in pts.items():
        if m == "b7":
            continue
        c = COL.get(m, GREY)
        ax.errorbar(
            e.mean(),
            b.mean(),
            xerr=e.std(ddof=1),
            yerr=b.std(ddof=1),
            fmt=grey_mk.get(m, "o"),
            ms=4.5 if m == "a5" else 3.6,
            mfc=c,
            mec=c,
            ecolor=c,
            elinewidth=0.7,
            capsize=1.5,
            zorder=4 if m in COL else 3,
        )
        if m in grey_mk:
            handles.append(
                Line2D([], [], ls="none", marker=grey_mk[m], ms=4.2, mfc=GREY, mec=GREY, label=NAMES[m])
            )
    lab = dict(
        b1=(160, 0.2555, "left"),
        b2=(70, 0.2155, "left"),
        b3=(555, 0.2215, "right"),
        b8=(152, 0.2433, "left"),
        a5=(140, 0.2145, "left"),
    )
    for m, (x, y, ha) in lab.items():
        e, b = pts[m]
        ax.annotate(
            NAMES[m],
            (e.mean(), b.mean()),
            (x, y),
            ha=ha,
            va="center",
            color=COL[m],
            arrowprops=dict(arrowstyle="-", lw=0.5, color=COL[m], shrinkA=1, shrinkB=2),
            zorder=5,
        )
    # B7 is off the scale: arrow at the top edge with its value
    e7, b7 = pts["b7"]
    ax.annotate(
        "",
        (e7.mean(), ylim[1]),
        (e7.mean(), ylim[1] - 0.008),
        annotation_clip=False,
        arrowprops=dict(arrowstyle="-|>", lw=0.7, color=GREY, mutation_scale=7, shrinkA=0, shrinkB=0),
    )
    ax.text(
        e7.mean() * 0.95,
        ylim[1] - 0.0007,
        f"{NAMES['b7']}\n({b7.mean():.3f})",
        ha="right",
        va="top",
        color=GREY,
        linespacing=1.0,
    )
    # one boxed legend above the axes (ablations and A11 in grey)
    ax.legend(
        handles=handles,
        loc="lower left",
        bbox_to_anchor=(0.0, 1.02),
        ncol=2,
        fontsize=8,
        handletextpad=0.3,
        borderaxespad=0.0,
        columnspacing=0.8,
        handlelength=1.0,
        borderpad=0.3,
        labelcolor=GREY,
    )
    ax.set_xscale("log")
    from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator

    ax.xaxis.set_major_locator(FixedLocator([50, 100, 200, 400]))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.0f}"))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xlim(42, 560)
    ax.set_ylim(*ylim)
    ax.set_yticks([0.21, 0.23, 0.25, 0.27])
    ax.set_xlabel("extension length (px, log scale) ↓", labelpad=1)
    ax.set_ylabel("Betti-0 error ↓")
    return pts


def cap_1a(c):
    return (
        "Completion support of the CGCP operator along a synthetic straight vessel with exact orientations "
        f"(radius 1.5 px): support across an 8 px gap is {c:.2f}, and 2 px past the vessel tip it is essentially "
        "zero, so gaps are bridged but vessels are not extended. Grey: vessel present."
    )


def cap_1b(pts):
    return (
        "Broken pieces (Betti-0 error) against false growth (extension length, log scale) on FIVES test (n = 200); "
        "lower-left is better. Markers: each model at its frozen threshold (fixed on validation), mean over 3 seeds; "
        "error bars are s.d. over seeds. Lines: thresholds 0.30–0.90 for U-Net, clDice, Skeleton Recall, Gap "
        f"closing and TangentNet (0.3 and 0.9 marked on TangentNet's curve), {AFTER}. Grey: ablations and A11 "
        "(Table I). One-sided support (A6) and fixed reach (A7) lie on top of TangentNet and are left out (see "
        f"text); FR-UNet (B7, Betti-0 error {pts['b7'][1].mean():.3f}) is off the scale (arrow). clDice (B2) was "
        "added after the test pass; seeds 1–2 of FR-UNet, Single orientation and TangentNet + Skeleton Recall were "
        "added after the test pass."
    )


def fig1(data, sweepdf):
    plt = style()
    c = None
    # (a) alone
    L, R, B = 0.62, 0.08, 0.42
    HA, HB = 1.4, 2.8  # (a) 1.4 in, (b) 2.8 in, together 4.2 in
    fig = plt.figure(figsize=(COL1, HA))
    ax = fig.add_axes([L / COL1, B / HA, (COL1 - L - R) / COL1, (HA - B - 0.1) / HA])
    c = draw_1a(ax)
    save(fig, "fig1a_support_curve", cap_1a(c), (COL1, HA))
    # (b) alone
    fig = plt.figure(figsize=(COL1, HB))
    ax = fig.add_axes([L / COL1, B / HB, (COL1 - L - R) / COL1, (HB - B - 0.45) / HB])
    pts = draw_1b(ax, data, sweepdf)
    save(fig, "fig1b_tradeoff", cap_1b(pts), (COL1, HB))
    # both, stacked: one column
    HT = HA + HB
    fig = plt.figure(figsize=(COL1, HT))
    a1 = fig.add_axes([L / COL1, (HB + B) / HT, (COL1 - L - R) / COL1, (HA - B - 0.15) / HT])
    a2 = fig.add_axes([L / COL1, B / HT, (COL1 - L - R) / COL1, (HB - B - 0.45) / HT])
    draw_1a(a1)
    draw_1b(a2, data, sweepdf)
    for ax_, s_, top in ((a1, "(a)", HT - 0.02), (a2, "(b)", HB - 0.02)):
        fig.text(0.02, top / HT, s_, fontsize=9, fontweight="bold", ha="left", va="top")
    save(fig, "fig1", "(a) " + cap_1a(c) + " (b) " + cap_1b(pts), (COL1, HT))


def network():
    plt = style()
    from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

    W, H = COL1, 1.3
    fig = plt.figure(figsize=(W, H))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.axis("off")
    fill = dict(io="#FFFFFF", enc="#EBEBEB", head="#FFFFFF", cgcp="#D9D9D9")  # plain greys

    def box(x, y, w, h, t, fc, bold=False):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="square,pad=0", fc=fc, ec="black", lw=0.5))
        ax.text(
            x + w / 2,
            y + h / 2,
            t,
            ha="center",
            va="center",
            fontsize=8,
            linespacing=1.0,
            fontweight="normal",
        )

    def arr(x0, y0, x1, y1):
        ax.add_patch(
            FancyArrowPatch(
                (x0, y0),
                (x1, y1),
                arrowstyle="-|>",
                mutation_scale=6,
                lw=0.5,
                color="black",
                shrinkA=0,
                shrinkB=0,
            )
        )

    yc = 0.65
    box(0.02, yc - 0.2, 0.4, 0.4, "image", fill["io"])
    box(0.51, yc - 0.36, 0.74, 0.72, "U-Net\nResNet-34", fill["enc"])
    heads = [("$p$", 1.02), ("$o$ (12)", 0.65), ("$r$", 0.28)]
    for t, y in heads:
        box(1.37, y - 0.14, 0.52, 0.28, t, fill["head"])
        arr(1.25, yc, 1.37, y)
        arr(1.89, y, 2.0, yc + (y - yc) * 0.5)
    box(2.0, yc - 0.36, 0.66, 0.72, "CGCP\n× 2", fill["cgcp"], bold=True)
    box(2.76, yc - 0.2, 0.72, 0.4, "vessel\nmap", fill["io"])
    arr(0.42, yc, 0.51, yc)
    arr(2.66, yc, 2.76, yc)
    cap = (
        "Network. A U-Net with a ResNet-34 encoder (ImageNet initialisation) has three output heads: vesselness p, "
        "orientation o (12 bins of 15°) and radius r. The CGCP refiner runs twice; it adds completion support from "
        "both sides along o, with a reach set by r (calibre gate). The threshold on the refined map is fixed on the "
        "FIVES validation set."
    )
    save(fig, "fig_network", cap, (W, H))


def sweep_fig():
    plt = style()
    f = os.path.join(supplement.OUT, "sweep", "sweep_per_image.csv")
    df = pd.read_csv(f)
    seedm = df.groupby(["model", "seed", "threshold"])[["betti0_err", "extension_px"]].mean().reset_index()
    tab = seedm.groupby(["model", "threshold"])[["betti0_err", "extension_px"]].mean().reset_index()
    frozen = {m: [paper.thr_of(r) for r in paper.runs_of(m if m != "b8" else "b1")] for m in COL}
    fig, axs = plt.subplots(1, 2, figsize=(COL2, 2.5), layout="constrained")
    for m in ("b1", "b2", "b3", "b8", "a5"):
        g = tab[tab["model"] == m].sort_values("threshold")
        for ax, k in zip(axs, ("betti0_err", "extension_px")):
            ax.plot(
                g["threshold"], g[k], "-o", ms=2.0, color=COL[m], lw=0.9 if m == "a5" else 0.7, label=NAMES[m]
            )
            for ft in frozen[m]:
                ax.plot(
                    [ft],
                    [np.interp(ft, g["threshold"], g[k])],
                    marker="*",
                    ms=6,
                    color=COL[m],
                    mec="k",
                    mew=0.3,
                    ls="none",
                )
    for ax, t, L in zip(axs, ("Betti-0 error ↓", "extension length (px) ↓"), ("(a)", "(b)")):
        ax.set_xlabel("threshold")
        ax.set_ylabel(t)
        ax.axvspan(0.30, 0.70, color="#f0f0f0", zorder=0, lw=0)
        letter(ax, L, x=-0.1)
    lo_, hi_ = axs[1].get_ylim()
    axs[1].legend(
        ncol=2,
        loc="upper left",
        bbox_to_anchor=(0.0, (335 - lo_) / (hi_ - lo_)),
        columnspacing=0.5,
        handlelength=1.0,
        handletextpad=0.4,
        borderaxespad=0.2,
    )
    cap = (
        "Threshold sweep on FIVES test (n = 200), recomputed from the saved test probability maps; "
        + AFTER
        + ". "
        "(a) Betti-0 error, (b) extension length, mean over 3 seeds. Stars: each seed's frozen threshold. Shaded: the "
        "planned 0.30–0.70 range (extended to 0.90 because clDice's and Skeleton Recall's frozen thresholds are "
        "0.69–0.82). Gap closing = U-Net's maps + gap closing run at each threshold. clDice (B2) was added after the "
        "test pass."
    )
    save(fig, "figS1_threshold_sweep", cap, (COL2, 2.5))


def galleries():
    """Full-image galleries composed from the saved gallery panels (results_eval/supplement/galleries)."""
    plt = style()
    from PIL import Image

    G = os.path.join(supplement.OUT, "galleries")
    choices = json.load(open(os.path.join(G, "choices.json")))
    cols = [
        "input",
        "ground_truth",
        "b1_errors",
        "b2_errors",
        "b3_errors",
        "b8_errors",
        "a5_errors",
        "a5_support",
    ]
    titles = [
        "image",
        "ground\ntruth",
        "U-Net",
        "clDice",
        "Skeleton\nRecall",
        "Gap\nclosing",
        "TangentNet",
        "TangentNet\nsupport",
    ]
    for k, cohort in enumerate(dict.fromkeys(c["cohort"] for c in choices)):
        rows = [c for c in choices if c["cohort"] == cohort]
        nr, nc = len(rows), len(cols)
        cw = (COL2 - 0.32) / nc
        H = 0.36 + nr * cw
        fig = plt.figure(figsize=(COL2, H))
        for i, p in enumerate(rows):
            for j, c in enumerate(cols):
                ax = fig.add_axes(
                    [
                        (0.32 + j * cw) / COL2,
                        (H - 0.36 - (i + 1) * cw) / H,
                        (cw - 0.02) / COL2,
                        (cw - 0.02) / H,
                    ]
                )
                f = os.path.join(G, cohort, p["id"], c + ".png")
                if os.path.exists(f):
                    im_ = np.asarray(Image.open(f).convert("RGB"))
                    if c == "ground_truth":
                        v = im_[..., 0] > 127
                        im_ = np.where(
                            v[..., None],
                            np.array([int(TP_C[i : i + 2], 16) for i in (1, 3, 5)], np.uint8),
                            np.uint8(255),
                        )
                    ax.imshow(im_, interpolation="nearest")
                else:
                    ax.imshow(np.full((10, 10, 3), 0.95))
                    ax.text(0.5, 0.5, "not\nevaluated", ha="center", va="center", transform=ax.transAxes)
                ax.set_xticks([])
                ax.set_yticks([])
                for s in ax.spines.values():
                    s.set_visible(False)
                if i == 0:
                    ax.set_title(titles[j], fontsize=8, pad=2, linespacing=1.0)
                if j == 0:
                    ax.set_ylabel(
                        f"{p['label'].split(', ')[-1]}\n{p['id']}" if cohort == "fives_test" else p["id"],
                        fontsize=8,
                        linespacing=1.0,
                    )
        coh = dict(fives_test="FIVES test", stare="STARE", chase_db1="CHASE_DB1", hrf="HRF")[cohort]
        cap = (
            f"{coh}: "
            + (
                "one image per disease class, the one whose TangentNet Betti-0 error (mean over seeds) is "
                "closest to the class median"
                if cohort == "fives_test"
                else "the image whose TangentNet Betti-0 error (mean over seeds) is closest to the cohort median; "
                "zero-shot" + ("; reference is observer 1" if cohort in ("stare", "chase_db1") else "")
            )
            + ". Seed 0 of each model at its frozen threshold (Gap closing uses U-Net's). Ground truth: dark grey on white. "
            + KEY
            + " Light grey: "
            "outside the field of view. TangentNet support: completion support, maximum over orientation bins. clDice "
            "(B2) was added after the test pass."
        )
        save(fig, f"figS{2 + k}_gallery_{cohort}", cap, (COL2, H))


def fig2(data):
    paper.setup_mpl = style
    paper.fig3(
        data,
        out_dir(),
        models=("b1", "b2", "b3", "a5"),
        failure=False,
        support=False,
        name="fig2_crops",
        ieee=dict(size=(COL2, 3.6), names=NAMES),
    )


def targets():
    import math

    plt = style()
    from matplotlib.patches import Rectangle
    from paper import CACHE, ROOT, load_record
    from tangentnet.targets.v2 import render_bins

    split = json.load(open(os.path.join(ROOT, "configs", "split_fives.json")))
    cache = os.path.join(CACHE, "fives")
    best = None
    for rid in sorted(split["train"]):
        js = load_record(cache, rid)["junctions"]
        nc = sum(1 for j in js if j["kind"] == "crossing" and len(j.get("axes", [])) >= 2)
        if best is None or nc > best[1]:
            best = (rid, nc)
    rid = best[0]
    rec = load_record(cache, rid)
    gt, skel = rec["gt"] > 0, rec["skeleton"] > 0
    occ = render_bins(rec["angles"].astype(np.float32), 12)
    cross = [j for j in rec["junctions"] if j["kind"] == "crossing" and len(j.get("axes", [])) >= 2]
    bif = [j for j in rec["junctions"] if j["kind"] == "bifurcation"]

    def sep(j):
        d_ = abs(j["axes"][0] - j["axes"][1]) % math.pi
        return min(d_, math.pi - d_)

    jc = max(cross, key=sep)
    cy, cx = (int(round(v)) for v in jc["centroid"])
    H = 32
    y0, x0 = max(0, cy - H), max(0, cx - H)

    def peaks(v):
        return [k for k in range(12) if v[k] > 0.5 and v[k] >= v[(k - 1) % 12] and v[k] > v[(k + 1) % 12]]

    W_, H_ = COL2, 2.3
    fig = plt.figure(figsize=(W_, H_))
    pw = 2.0
    axs = [fig.add_axes([(0.02 + k * (pw + 0.2)) / W_, 0.05 / H_, pw / W_, pw / H_]) for k in range(3)]
    ax = axs[0]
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
    ax.legend(loc="lower left", fontsize=8, frameon=True, handletextpad=0.2, borderpad=0.3)
    ax = axs[1]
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
    ax = axs[2]
    im = ax.imshow(np.where(gt, rec["radius"].astype(np.float32), np.nan), cmap="viridis")
    cax = fig.add_axes([(0.02 + 2 * (pw + 0.2) + pw + 0.03) / W_, 0.25 / H_, 0.07 / W_, 1.6 / H_])
    cb = fig.colorbar(im, cax=cax)
    cb.set_label("radius target (px)")
    for ax, L in zip(axs, ("(a)", "(b)", "(c)")):
        ax.axis("off")
        fig.text(
            ax.get_position().x0,
            (0.05 + pw + 0.04) / H_,
            L,
            fontsize=9,
            fontweight="bold",
            ha="left",
            va="bottom",
        )
    nj = sum(
        1
        for j in rec["junctions"]
        if y0 <= j["centroid"][0] < y0 + 2 * H and x0 <= j["centroid"][1] < x0 + 2 * H
    )
    cap = (
        f"Training targets for FIVES training image {rid}, the training image with the most crossings ({best[1]}). "
        "(a) Skeleton with crossings (circles) and bifurcations (triangles); the orange box is the crop in (b). "
        "(b) Orientation targets in the crop: every orientation bin above 0.5 that is a local maximum, drawn as a "
        f"short line; at the crossing centre (circle) two orientations are set ({', '.join(on)}). Two or more orientations "
        f"are set only inside junction discs (crossings and bifurcations; radius = junction radius + 3 px); this crop "
        f"contains {nj} junctions, so many marks have two lines. (c) Radius target "
        "inside the vessel mask."
    )
    save(fig, "figS6_targets_crossing", cap, (W_, H_))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument(
        "--local", action="store_true", help="skip the figures that need the saved predictions/cache"
    )
    a = ap.parse_args()
    data = supplement.load_data()
    sweepdf = pd.read_csv(os.path.join(supplement.OUT, "sweep", "sweep_per_image.csv"))
    fig1(data, sweepdf)
    network()
    sweep_fig()
    galleries()
    if not a.local:
        fig2(paper.load_all()[0])
        targets()
    print(
        "figures in",
        out_dir(),
        ":",
        sorted(os.path.basename(f) for f in glob.glob(os.path.join(out_dir(), "*.pdf"))),
    )


if __name__ == "__main__":
    main()
