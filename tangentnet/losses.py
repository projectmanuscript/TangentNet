"""Losses."""

from __future__ import annotations

import torch
import torch.nn.functional as F


def seg_loss(z, y, fov):
    bce = F.binary_cross_entropy_with_logits(z, y, reduction="none")
    bce = (bce * fov).sum() / fov.sum().clamp_min(1)
    p = torch.sigmoid(z) * fov
    yy = y * fov
    inter = (p * yy).sum((1, 2, 3))
    dice = 1 - (2 * inter + 1) / (p.sum((1, 2, 3)) + yy.sum((1, 2, 3)) + 1)
    return bce + dice.mean()


def step_weights(n_steps: int):
    if n_steps == 0:
        return [1.0]
    w = [1.0] * n_steps + [2.0]
    return [x / sum(w) for x in w]


def orientation_loss_multi(o_logit, o_star, w_o, pos_weight=1.0):
    pw = torch.tensor(pos_weight, device=o_logit.device, dtype=o_logit.dtype)
    l = F.binary_cross_entropy_with_logits(o_logit, o_star, pos_weight=pw, reduction="none").mean(
        1, keepdim=True
    )
    return (l * w_o).sum() / w_o.sum().clamp_min(1)


def orientation_loss_single(v, theta, w_o):
    ok = ~torch.isnan(theta)
    t = torch.where(ok, theta, torch.zeros_like(theta))
    tgt = torch.cat([torch.cos(2 * t), torch.sin(2 * t)], 1)
    w = w_o * ok
    l = ((v - tgt) ** 2).sum(1, keepdim=True)
    return (l * w).sum() / w.sum().clamp_min(1)


def radius_loss(r, r_star, w_r, beta=0.1):
    ok = r_star > 0
    w = w_r * ok
    l = F.smooth_l1_loss(
        torch.log(r.clamp_min(1e-3)), torch.log(r_star.clamp_min(1e-3)), beta=beta, reduction="none"
    )
    return (l * w).sum() / w.sum().clamp_min(1)


def skeleton_recall_loss(z, skel_tube, fov):
    p = torch.sigmoid(z) * fov
    s = skel_tube * fov
    return 1 - ((p * s).sum() + 1) / (s.sum() + 1)


def _soft_erode(x):
    return -F.max_pool2d(-x, 3, 1, 1)


def _soft_dilate(x):
    return F.max_pool2d(x, 3, 1, 1)


def soft_skel(x, iters=10):
    x1 = _soft_dilate(_soft_erode(x))
    skel = F.relu(x - x1)
    for _ in range(iters):
        x = _soft_erode(x)
        x1 = _soft_dilate(_soft_erode(x))
        delta = F.relu(x - x1)
        skel = skel + F.relu(delta - skel * delta)
    return skel


def cldice_loss(z, y, fov, iters=10):
    p = torch.sigmoid(z) * fov
    yy = y * fov
    sp, sy = soft_skel(p, iters), soft_skel(yy, iters)
    tprec = ((sp * yy).sum() + 1) / (sp.sum() + 1)
    tsens = ((sy * p).sum() + 1) / (sy.sum() + 1)
    return 1 - 2 * tprec * tsens / (tprec + tsens)


def total_loss(out, batch, cfg):
    y, fov = batch["vessel"], batch["fov"]
    logits = [out["z0"]] + list(out["zs"])
    ws = step_weights(len(out["zs"]))
    parts = {}
    L = 0
    for i, (w, z) in enumerate(zip(ws, logits)):
        l = seg_loss(z, y, fov)
        parts[f"seg{i}"] = float(l.detach())
        L = L + w * l
    if cfg["mode"] == "multi":
        lo = orientation_loss_multi(out["o_logit"], batch["o_star"], batch["w_o"], cfg.get("pos_w", 1.0))
    elif cfg["mode"] == "single":
        lo = orientation_loss_single(out["o_logit"], batch["theta"], batch["w_o"])
    else:
        lo = None
    if lo is not None:
        lr = radius_loss(out["r"], batch["radius"], batch["w_r"])
        L = L + cfg.get("lam_o", 0.5) * lo + cfg.get("lam_r", 0.5) * lr
        parts["orient"], parts["radius"] = float(lo.detach()), float(lr.detach())
    if cfg.get("lam_sk", 0) > 0:
        ls = skeleton_recall_loss(out["logit"], batch["skel_tube"], fov)
        L = L + cfg["lam_sk"] * ls
        parts["skel_recall"] = float(ls.detach())
    if cfg.get("lam_cl", 0) > 0:
        lc = cldice_loss(out["logit"], y, fov)
        L = L + cfg["lam_cl"] * lc
        parts["cldice"] = float(lc.detach())
    parts["total"] = float(L.detach())
    return L, parts
