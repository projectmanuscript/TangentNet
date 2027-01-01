"""Image panels for the method figure (draw.io), cut from one FIVES test image."""

from __future__ import annotations

import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))

from tangentnet.data import load_record  # noqa: E402

RUNS = os.path.join(ROOT, "runs")
CACHE = os.path.join(ROOT, "cache")
RIDS = ("test_75_D", "test_28_A")
HALF = 128  # crop is 256 x 256 px
UP = 3  # nearest-neighbour upscale for the PNGs


def thr(run):
    with open(os.path.join(RUNS, run, "threshold.json")) as f:
        return json.load(f)["threshold"]


def pred(run, rid):
    p = np.load(os.path.join(RUNS, run, "pred", "fives_test", f"{rid}.npz"))["prob"].astype(np.float32)
    return p >= thr(run)


def heads(rgb, run="a5_s0"):
    import torch

    from tangentnet.data import prepare_input, to_tensor_input
    from tangentnet.infer import _pad32
    from tangentnet.model import build_model

    with open(os.path.join(RUNS, run, "config.json")) as f:
        cfg = dict(json.load(f), pretrained=0)
    model = build_model(cfg)
    ckpt = torch.load(os.path.join(RUNS, run, "best.pt"), map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["model"])
    model.eval()
    x, H, W = _pad32(to_tensor_input(prepare_input(rgb))[None])
    with torch.no_grad():
        f = model.backbone(x)
        z0, o_logit, r = model.head(f)
        o = torch.sigmoid(o_logit)
        zs, C = model.cgcp(z0, o, r)
    crop = lambda t: t[0, ..., :H, :W].numpy()  # noqa: E731
    return dict(
        p=1 / (1 + np.exp(-crop(z0)[0])),
        o=crop(o),
        r=crop(r)[0],
        C=crop(C).max(0),
        prob=1 / (1 + np.exp(-crop(zs[-1])[0])),
    )


def gap_piece(rec, a5, b1):
    """Rule 1 of the qualitative figure."""
    from scipy import ndimage as ndi

    fov = ndi.binary_erosion(rec["fov"] > 0, iterations=30)
    lab, _ = ndi.label((rec["gt"] > 0) & a5 & ~b1 & fov, structure=np.ones((3, 3)))
    lb1, _ = ndi.label(b1, structure=np.ones((3, 3)))
    best = None
    for k, sl in enumerate(ndi.find_objects(lab), 1):
        comp = lab[sl] == k
        ring = ndi.binary_dilation(comp, iterations=2, structure=np.ones((3, 3)))
        touch = np.unique(lb1[sl][ring])
        key = (len(touch[touch > 0]) >= 2, int(comp.sum()))
        if best is None or key > best[0]:
            best = (key, [int(round(v)) for v in ndi.center_of_mass(lab == k)])
    return best


def save(a, path):
    from PIL import Image

    a = np.clip(a, 0, 1) if a.dtype != np.uint8 else a
    if a.dtype != np.uint8:
        a = (a * 255 + 0.5).astype(np.uint8)
    a = np.repeat(np.repeat(a, UP, 0), UP, 1)
    Image.fromarray(a).save(path)


def stretch(im):
    lo, hi = np.percentile(im, [1, 99])
    return np.clip((im - lo) / (hi - lo + 1e-6), 0, 1)


def main():
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import colormaps
    from matplotlib.colors import hsv_to_rgb
    from PIL import Image, ImageDraw

    out = os.path.join(ROOT, os.environ.get("TN_METHOD_OUT", "results_eval/method_v1"))
    os.makedirs(out, exist_ok=True)

    pick = None
    for rid in RIDS:
        rec_ = load_record(os.path.join(CACHE, "fives"), rid)
        a5_, b1_ = pred("a5_s0", rid), pred("b1_s0", rid)
        key, c = gap_piece(rec_, a5_, b1_)
        if pick is None or key > pick[0]:
            pick = (key, c, rid, rec_, a5_, b1_)
    _, (gy, gx), RID, rec, a5, b1 = pick
    cy, cx = gy, gx
    H, W = rec["gt"].shape
    cy, cx = min(max(cy, HALF), H - HALF), min(max(cx, HALF), W - HALF)
    sl = np.s_[cy - HALF : cy + HALF, cx - HALF : cx + HALF]

    h = heads(rec["rgb"])
    gt = rec["gt"][sl] > 0
    rgb = rec["rgb"].astype(np.float32) / 255

    # whole image with the crop marked
    th = Image.fromarray((stretch(rgb) * 255).astype(np.uint8)).resize((512, 512 * H // W), Image.LANCZOS)
    s = 512 / W
    ImageDraw.Draw(th).rectangle(
        [(cx - HALF) * s, (cy - HALF) * s, (cx + HALF) * s, (cy + HALF) * s], outline=(255, 255, 255), width=3
    )
    th.save(os.path.join(out, "input_full.png"))

    save(stretch(rgb[sl]), os.path.join(out, "input_crop.png"))

    p = h["p"][sl]
    save(1 - p[..., None].repeat(3, -1) * 0.85, os.path.join(out, "head_p.png"))

    o = h["o"][:, cy - HALF : cy + HALF, cx - HALF : cx + HALF]
    K = o.shape[0]
    hue = o.argmax(0) / K
    hsv = np.stack([hue, np.full_like(hue, 0.85), np.clip(p * o.max(0) * 1.2, 0, 1)], -1)
    save(hsv_to_rgb(hsv), os.path.join(out, "head_o.png"))

    r = h["r"][sl]
    lo, hi = np.percentile(r[p > 0.5], [5, 95])
    vr = colormaps["viridis"](np.clip((r - lo) / (hi - lo), 0, 1))[..., :3]
    save(np.where((p > 0.5)[..., None], vr, 0.0), os.path.join(out, "head_r.png"))
    bar = colormaps["viridis"](np.linspace(0, 1, 256))[None, :, :3].repeat(16, 0)
    save(bar, os.path.join(out, "radius_bar.png"))

    C = h["C"][sl]
    save(colormaps["inferno"](np.clip(C, 0, 1))[..., :3], os.path.join(out, "support_C.png"))

    GREY, YELLOW, ORANGE = (0.25, 0.25, 0.25), (0.89, 0.75, 0.0), (0.84, 0.37, 0.0)
    A, B = a5[sl], b1[sl]

    def paint(M, ours):
        im = np.ones(M.shape + (3,))
        im[M] = GREY
        im[gt & ~M] = YELLOW
        if ours:
            im[M & ~B & gt] = ORANGE
        return im

    save(paint(A, True), os.path.join(out, "output.png"))
    im = np.ones(B.shape + (3,))
    im[B] = (0.25, 0.25, 0.25)
    save(im, os.path.join(out, "unet.png"))

    for k in range(0, K, 3):
        v = np.clip(p * o[k] * 1.2, 0, 1)
        save(
            hsv_to_rgb(np.stack([np.full_like(v, k / K), np.full_like(v, 0.85), v], -1)),
            os.path.join(out, f"head_o_bin{k:02d}.png"),
        )

    zy, zx = gy - (cy - HALF), gx - (cx - HALF)  # the gap piece, in crop coordinates
    Z = 24
    zy, zx = min(max(zy, Z), 2 * HALF - Z), min(max(zx, Z), 2 * HALF - Z)
    zs = np.s_[zy - Z : zy + Z, zx - Z : zx + Z]
    for name, M in (("zoom_unet", B), ("zoom_a5", A)):
        im = paint(M, name == "zoom_a5")[zs]
        save(np.repeat(np.repeat(im, 2, 0), 2, 1), os.path.join(out, name + ".png"))

    # orientation wheel legend: 12 bins, 0-180 degrees
    n = 256
    yy, xx = np.mgrid[-1 : 1 : n * 1j, -1 : 1 : n * 1j]
    ang = np.mod(np.arctan2(-yy, xx), np.pi)
    rad = np.hypot(xx, yy)
    hue = np.floor(ang / np.pi * K) / K
    wheel = hsv_to_rgb(np.stack([hue, np.full_like(hue, 0.85), np.ones_like(hue)], -1))
    alpha = ((rad < 1) & (rad > 0.45)).astype(np.float32)
    Image.fromarray((np.dstack([wheel, alpha]) * 255).astype(np.uint8)).save(os.path.join(out, "wheel.png"))

    info = dict(
        image=RID,
        centre=[cy, cx],
        size=2 * HALF,
        upscale=UP,
        K=K,
        run="a5_s0",
        threshold=thr("a5_s0"),
        radius_range_px=[round(float(lo), 2), round(float(hi), 2)],
        recovered_px=int((A & ~B & gt).sum()),
        missed_px_a5=int((gt & ~A)[zs].sum()),
        missed_px_unet=int((gt & ~B)[zs].sum()),
        zoom_centre=[zy, zx],
        zoom_size=2 * Z,
    )
    with open(os.path.join(out, "panels.json"), "w") as f:
        json.dump(info, f, indent=1)
    print(json.dumps(info))


if __name__ == "__main__":
    main()
