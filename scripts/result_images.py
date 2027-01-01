"""Result images from the frozen models' saved predictions (no training, no generative images)."""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from paper import CACHE, FN_C, FP_C, TP_C, RES, RUNS, a5_support, runs_of, savefig, setup_mpl, thr_of
from tangentnet.data import load_record

MODELS = ["b1", "b2", "b3", "b8", "a5"]
COHORTS = [
    ("fives_test", "fives", "FIVES test"),
    ("stare", "stare", "STARE"),
    ("chase_db1", "chase_db1", "CHASE_DB1"),
    ("hrf", "hrf", "HRF"),
]
CLASSES = ["AMD", "DR", "glaucoma", "normal"]


def rgb(h):
    return np.array([int(h[j : j + 2], 16) / 255 for j in (1, 3, 5)])


def a5_betti0(cohort):
    dfs = [
        pd.read_csv(os.path.join(RUNS, r, "eval", f"{cohort}.csv")).set_index("id")
        for r in runs_of("a5")
        if os.path.exists(os.path.join(RUNS, r, "eval", f"{cohort}.csv"))
    ]
    b = pd.concat([d["betti0_err"] for d in dfs], axis=1).mean(1)
    return b, dfs[0]["cls"] if "cls" in dfs[0] else None


def closest_to_median(s):
    s = s.dropna().sort_index()
    med = s.median()
    return (s - med).abs().idxmin(), float(med), float(s[(s - med).abs().idxmin()])


def pick_images():
    picks = []
    for cohort, cache, label in COHORTS:
        b, cls = a5_betti0(cohort)
        if cohort == "fives_test":
            for c in CLASSES:
                cls_norm = cls.astype(str).str.lower()
                sub = b[cls_norm.reindex(b.index) == c.lower()]
                rid, med, val = closest_to_median(sub)
                picks.append(
                    dict(
                        cohort=cohort,
                        cache=cache,
                        label=f"{label}, {c}",
                        id=rid,
                        median=med,
                        a5_betti0=val,
                        n=int(len(sub)),
                    )
                )
        else:
            rid, med, val = closest_to_median(b)
            picks.append(
                dict(
                    cohort=cohort, cache=cache, label=label, id=rid, median=med, a5_betti0=val, n=int(len(b))
                )
            )
    return picks


def prediction(model, cohort, rid):
    run = f"{model}_s0"
    f = os.path.join(RUNS, run, "pred", cohort, f"{rid}.npz")
    if not (os.path.exists(f) and os.path.exists(os.path.join(RUNS, run, "threshold.json"))):
        return None
    return np.load(f)["prob"].astype(np.float32) >= thr_of(run)


def error_rgb(pred, gt, fov):
    out = np.ones(gt.shape + (3,))
    out[pred & gt] = rgb(TP_C)
    out[gt & ~pred] = rgb(FN_C)
    out[pred & ~gt] = rgb(FP_C)
    out[~fov] = 0.85
    return out


def save_png(path, arr):
    from PIL import Image

    a = np.asarray(arr)
    if a.dtype == bool:
        a = a.astype(np.uint8) * 255
    elif a.dtype != np.uint8:
        a = (np.clip(a, 0, 1) * 255).round().astype(np.uint8)
    Image.fromarray(a).save(path)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=os.path.join(RES, "paper", "outputs"))
    a = ap.parse_args()
    import matplotlib.cm as cm

    plt = setup_mpl()
    os.makedirs(a.out, exist_ok=True)
    picks = pick_images()
    by_cohort = {}
    for p in picks:
        rec = load_record(os.path.join(CACHE, p["cache"]), p["id"])
        gt = rec["gt"] > 0
        fov = rec["fov"] > 0 if "fov" in rec else np.ones_like(gt)
        d = os.path.join(a.out, p["cohort"], p["id"])
        os.makedirs(d, exist_ok=True)
        save_png(os.path.join(d, "input.png"), rec["rgb"].astype(np.uint8))
        save_png(os.path.join(d, "ground_truth.png"), gt)
        preds, errs = {}, {}
        for m in MODELS:
            pm = prediction(m, p["cohort"], p["id"])
            preds[m] = pm
            if pm is None:
                continue
            errs[m] = error_rgb(pm, gt, fov)
            save_png(os.path.join(d, f"{m}_prediction.png"), pm)
            save_png(os.path.join(d, f"{m}_errors.png"), errs[m])
        sup = a5_support(rec["rgb"])
        vmax = max(1e-6, float(np.percentile(sup, 99.5)))
        save_png(os.path.join(d, "a5_support.png"), cm.magma(np.clip(sup / vmax, 0, 1))[..., :3])
        p["models_shown"] = [m for m in MODELS if preds[m] is not None]
        p["models_not_evaluated"] = [m for m in MODELS if preds[m] is None]
        by_cohort.setdefault(p["cohort"], []).append((p, rec["rgb"], gt, errs, sup, vmax))
        print("done", p["cohort"], p["id"], flush=True)

    titles = (
        ["input", "ground truth"] + [m.upper() + (" ‡" if m == "b2" else "") for m in MODELS] + ["A5 support"]
    )
    for cohort, rows in by_cohort.items():
        H, W = rows[0][2].shape
        cw = 1.05
        fig, axs = plt.subplots(
            len(rows), len(titles), figsize=(cw * len(titles), cw * H / W * len(rows) + 0.3), squeeze=False
        )
        for i, (p, img, gt, errs, sup, vmax) in enumerate(rows):
            panels = [img, gt] + [errs.get(m) for m in MODELS] + [sup]
            for j, pn in enumerate(panels):
                ax = axs[i, j]
                ax.set_xticks([])
                ax.set_yticks([])
                for s in ax.spines.values():
                    s.set_visible(False)
                if pn is None:
                    ax.imshow(np.full(gt.shape + (3,), 0.95))
                    ax.text(
                        0.5,
                        0.5,
                        "not\nevaluated",
                        ha="center",
                        va="center",
                        fontsize=6,
                        transform=ax.transAxes,
                    )
                elif j == 1:
                    g_ = np.ones(pn.shape + (3,))
                    g_[pn > 0] = rgb(TP_C)
                    ax.imshow(g_, interpolation="nearest")
                elif j == len(titles) - 1:
                    ax.imshow(pn, cmap="magma", vmin=0, vmax=vmax)
                else:
                    ax.imshow(pn, interpolation="nearest" if j > 1 else "antialiased")
                if i == 0:
                    ax.set_title(titles[j], fontsize=7)
            axs[i, 0].set_ylabel(f"{p['label'].split(', ')[-1]}\n{p['id']}", fontsize=6)
        lbl = rows[0][0]["label"].split(",")[0]
        n_note = "; ".join(f"{r[0]['label'].split(', ')[-1]}: n = {r[0]['n']}" for r in rows)
        cap = (
            f"{lbl}: the image whose A5 Betti-0 error (mean over seeds) is closest to the "
            f"{'class' if cohort == 'fives_test' else 'cohort'} median ({n_note}). Seed 0 of each model at its frozen "
            "threshold (fixed on FIVES validation; B8 uses B1's). Dark grey: vessel found; yellow: missed (false "
            "negative); blue: false positive; light grey: outside the field of view. A5 support: completion support, "
            "max over orientation bins, frozen A5 seed 0."
            + " ‡ B2 was added after the test pass and evaluated once on every cohort (DECISIONS 21, 23)."
        )
        if cohort != "fives_test":
            cap += (
                " External cohort, zero-shot; reference is observer 1."
                if cohort in ("stare", "chase_db1")
                else " External cohort, zero-shot."
            )
        fig.subplots_adjust(wspace=0.03, hspace=0.04)
        fig.text(0.02, -0.01, cap, fontsize=5.5, wrap=True, va="top")
        savefig(fig, a.out, f"gallery_{cohort}")
        plt.close(fig)
    json.dump(picks, open(os.path.join(a.out, "choices.json"), "w"), indent=1)
    print("done:", a.out)


if __name__ == "__main__":
    main()
