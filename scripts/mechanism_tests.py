"""Operator mechanism tests."""

from __future__ import annotations

import argparse
import json
import math
import os
import sys

import cv2
import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from tangentnet.cgcp.propagation import CGCP
from tangentnet.targets.v2 import render_bins

S = 160
C0 = S // 2


def line(mask, ang, r, angles, x0=None, x1=None):
    """Draw a line through the centre at angle ang (deg), between signed arc positions x0..x1."""
    yy, xx = np.mgrid[0:S, 0:S]
    t = (xx - C0) * math.cos(math.radians(ang)) + (yy - C0) * math.sin(math.radians(ang))
    d = np.abs(-(xx - C0) * math.sin(math.radians(ang)) + (yy - C0) * math.cos(math.radians(ang)))
    m = d <= r
    if x0 is not None:
        m &= t >= x0
    if x1 is not None:
        m &= t <= x1
    mask |= m
    a = angles[..., 0]
    put = m & np.isnan(a)
    a[put] = math.radians(ang) % math.pi
    second = m & ~put & (np.abs(a - math.radians(ang) % math.pi) > 1e-6)
    angles[..., 1][second] = math.radians(ang) % math.pi
    return mask, t


def pattern(name):
    mask = np.zeros((S, S), bool)
    ang = np.full((S, S, 3), np.nan, np.float32)
    r = 1.5
    if name == "tip":
        mask, t = line(mask, 0, r, ang, x1=0)
        probe = (C0, C0 + 2)
    elif name in ("gap8", "gap16"):
        g = int(name[3:])
        mask, _ = line(mask, 0, r, ang, x1=-g / 2)
        mask, _ = line(mask, 0, r, ang, x0=g / 2)
        probe = (C0, C0)
    elif name in ("nick45", "nick20"):
        a = int(name[4:])
        mask, _ = line(mask, a, r, ang)  # crossing vessel, continuous
        mask, _ = line(mask, 0, r, ang, x1=-4 - 8)
        mask, _ = line(mask, 0, r, ang, x0=-4)
        probe = (C0, C0 - 8)
    elif name.startswith("blob"):
        R = int(name[4:].split("_")[0])
        yy, xx = np.mgrid[0:S, 0:S]
        mask = np.hypot(yy - C0, xx - C0) <= R
        psi = np.mod(np.arctan2(yy - C0, xx - C0), np.pi)
        ring = name.endswith("ring")
        ang[..., 0] = np.where(mask, np.mod(psi + (np.pi / 2 if ring else 0), np.pi), np.nan)
        r = R
        probe = (C0, C0)
    return mask, ang, r, probe


def support(mask, o, r, prop="lifted", two_sided=True, radius_adaptive=True, single=False):
    op = CGCP(prop=prop, two_sided=two_sided, radius_adaptive=radius_adaptive, checkpoint=False)
    p = torch.from_numpy(mask.astype(np.float32))[None, None]
    oo = torch.from_numpy(o)[None]
    rr = torch.full_like(p, float(r))
    with torch.no_grad():
        C, _ = op.support(p, oo if prop == "lifted" else None, rr)
    return C[0].max(0)[0].numpy()


def single_tangent(o):
    K = o.shape[0]
    th = np.arange(K) * np.pi / K
    z = (o * np.exp(2j * th)[:, None, None]).sum(0)
    a = np.where(np.abs(z) > 1e-6, np.mod(0.5 * np.angle(z), np.pi), np.nan)
    return render_bins(a[..., None], K) * np.minimum(np.abs(z), 1)[None]


def run_tests(o_fn):
    """o_fn(name, mask, angles) -> occupancy (K,S,S)."""
    res = {}
    for name in ("tip", "gap8", "gap16", "nick45", "nick20"):
        m, a, r, (py, px) = pattern(name)
        o = o_fn(name, m, a)
        C = support(m, o, r)
        if name == "tip":
            res[name] = dict(
                ours=float(C[py, px]), one_sided=float(support(m, o, r, two_sided=False)[py, px])
            )
        elif name.startswith("gap"):
            res[name] = dict(
                ours=float(C[py, px]),
                one_sided=float(support(m, o, r, two_sided=False)[py, px]),
                isotropic=float(support(m, o, r, prop="iso")[py, px]),
            )
        else:
            res[name] = dict(
                ours=float(C[py, px]), single_tangent=float(support(m, single_tangent(o), r)[py, px])
            )
    for R in (16, 4):
        ref_m, ref_a, _, _ = pattern("gap8")
        yy, xx = np.mgrid[0:S, 0:S]
        vm = np.abs(yy - C0) <= R
        va = np.where(vm, 0.0, np.nan)[..., None].astype(np.float32)
        vref = support(
            vm, o_fn("vessel", vm, np.concatenate([va, np.full((S, S, 2), np.nan, np.float32)], -1)), R
        )[C0, C0]
        for kind in ("ring", "radial"):
            m, a, r, (py, px) = pattern(f"blob{R}_{kind}")
            o = o_fn(f"blob{R}_{kind}", m, a)
            res[f"blob{R}_{kind}"] = dict(
                ours=float(support(m, o, r)[m].max() / max(vref, 1e-9)),
                fixed_reach16=float(support(m, o, r, radius_adaptive=False)[m].max() / max(vref, 1e-9)),
            )
    return res


def exact_o(name, mask, angles):
    return render_bins(angles, 12) * mask[None]


def predicted_o_factory(run, seed):
    from tangentnet.data import prepare_input, to_tensor_input
    from tangentnet.infer import predict
    from tangentnet.model import build_model
    from tangentnet.synth import make_bench_image

    cfg = dict(json.load(open(os.path.join(run, "config.json"))), pretrained=0)
    model = build_model(cfg)
    model.load_state_dict(
        torch.load(os.path.join(run, "best.pt"), map_location="cpu", weights_only=False)["model"]
    )
    model.eval()
    bg = make_bench_image(seed, size=512, fov_diameter=500, n_blobs=(0, 1), n_dots=(0, 1), n_exudates=(0, 1))[
        "rgb"
    ]

    def f(name, mask, angles):
        y0 = 256 - S // 2
        img = bg[y0 : y0 + S, y0 : y0 + S].astype(np.float32)
        prof = cv2.GaussianBlur(mask.astype(np.float32), (0, 0), 0.7)
        img = img * (1 - 0.35 * prof[..., None] * np.array([0.6, 1.0, 0.9]))
        x = to_tensor_input(prepare_input(np.clip(img, 0, 255).astype(np.uint8)))
        _, o, _ = predict(model, x, "whole", amp=False)
        return o * mask[None]

    return f


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", default=None)
    ap.add_argument("--seeds", default="8000-8009")
    ap.add_argument("--out", default=os.path.join(ROOT, "results_eval", "mechanism_tests.json"))
    a = ap.parse_args()
    out = dict(exact=run_tests(exact_o))
    if a.run:
        s0, s1 = (int(v) for v in a.seeds.split("-"))
        per = [run_tests(predicted_o_factory(a.run, s)) for s in range(s0, s1 + 1)]
        out["predicted"] = {
            k: {kk: float(np.mean([p[k][kk] for p in per])) for kk in per[0][k]} for k in per[0]
        }
        out["note"] = (
            "predicted orientations from a model trained on FIVES, on synthetic renders (domain shift)"
        )
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(out, open(a.out, "w"), indent=1)
    for k, v in out["exact"].items():
        extra = f" | predicted: {out['predicted'][k]}" if "predicted" in out else ""
        print(f"{k:12s} {json.dumps({kk: round(vv, 3) for kk, vv in v.items()})}{extra}")


if __name__ == "__main__":
    main()
