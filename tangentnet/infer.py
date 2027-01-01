"""Inference."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F


def _pad32(x):
    H, W = x.shape[-2:]
    ph, pw = (-H) % 32, (-W) % 32
    if ph or pw:
        x = F.pad(x, (0, pw, 0, ph), mode="reflect")
    return x, H, W


@torch.no_grad()
def _forward(model, x, amp):
    dev = x.device.type
    with torch.autocast(device_type=dev, enabled=amp and dev == "cuda"):
        out = model(x)
    p = torch.sigmoid(out["logit"].float())
    o = out["o"].float() if out["o"] is not None else None
    r = out["r"].float() if out["r"] is not None else None
    return p, o, r


@torch.no_grad()
def infer_whole(model, x, amp=True):
    xp, H, W = _pad32(x)
    p, o, r = _forward(model, xp, amp)
    crop = lambda t: None if t is None else t[..., :H, :W]
    return crop(p), crop(o), crop(r)


def _gauss_window(T, sigma_frac=0.125):
    ax = np.arange(T) - (T - 1) / 2
    g = np.exp(-(ax**2) / (2 * (sigma_frac * T) ** 2))
    w = np.outer(g, g)
    return np.maximum(w / w.max(), 1e-3).astype(np.float32)


def _starts(n, T, step):
    if n <= T:
        return [0]
    s = list(range(0, n - T, step)) + [n - T]
    return sorted(set(s))


@torch.no_grad()
def infer_tiled(model, x, tile=512, overlap=0.5, amp=True):
    _, _, H, W = x.shape
    xp = x
    if H < tile or W < tile:
        xp = F.pad(x, (0, max(0, tile - W), 0, max(0, tile - H)), mode="reflect")
    _, _, Hp, Wp = xp.shape
    step = int(tile * (1 - overlap))
    w = torch.from_numpy(_gauss_window(tile)).to(x.device)[None, None]
    acc_p = torch.zeros(1, 1, Hp, Wp, device=x.device)
    acc_w = torch.zeros(1, 1, Hp, Wp, device=x.device)
    acc_o = acc_r = None
    for y0 in _starts(Hp, tile, step):
        for x0 in _starts(Wp, tile, step):
            p, o, r = _forward(model, xp[..., y0 : y0 + tile, x0 : x0 + tile], amp)
            acc_p[..., y0 : y0 + tile, x0 : x0 + tile] += p * w
            acc_w[..., y0 : y0 + tile, x0 : x0 + tile] += w
            if o is not None:
                if acc_o is None:
                    acc_o = torch.zeros(1, o.shape[1], Hp, Wp, device=x.device)
                    acc_r = torch.zeros(1, 1, Hp, Wp, device=x.device)
                acc_o[..., y0 : y0 + tile, x0 : x0 + tile] += o * w
                acc_r[..., y0 : y0 + tile, x0 : x0 + tile] += r * w
    p = (acc_p / acc_w)[..., :H, :W]
    o = None if acc_o is None else (acc_o / acc_w)[..., :H, :W]
    r = None if acc_r is None else (acc_r / acc_w)[..., :H, :W]
    return p, o, r


def predict(model, img_tensor, mode="whole", amp=True):
    dev = next(model.parameters()).device
    x = img_tensor[None].to(dev)
    fn = infer_whole if mode == "whole" else infer_tiled
    p, o, r = fn(model, x, amp=amp)
    np_ = lambda t: None if t is None else t[0].cpu().numpy()
    return np_(p)[0], np_(o), None if r is None else np_(r)[0]
