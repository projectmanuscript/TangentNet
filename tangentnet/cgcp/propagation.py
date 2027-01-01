"""Calibre-Gated Completion Propagation (CGCP)."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def _shift_grid_sample(u: torch.Tensor, dx: torch.Tensor, dy: torch.Tensor) -> torch.Tensor:
    B, C, H, W = u.shape
    ys = torch.arange(H, device=u.device, dtype=u.dtype)
    xs = torch.arange(W, device=u.device, dtype=u.dtype)
    gy, gx = torch.meshgrid(ys, xs, indexing="ij")
    sx = gx[None] + dx.view(C, 1, 1).to(u.dtype)
    sy = gy[None] + dy.view(C, 1, 1).to(u.dtype)
    grid = torch.stack([2 * sx / max(W - 1, 1) - 1, 2 * sy / max(H - 1, 1) - 1], -1)
    grid = grid[None].expand(B, C, H, W, 2).reshape(B * C, H, W, 2)
    out = F.grid_sample(
        u.reshape(B * C, 1, H, W), grid, mode="bilinear", padding_mode="zeros", align_corners=True
    )
    return out.view(B, C, H, W)


def _shift(u: torch.Tensor, dx: torch.Tensor, dy: torch.Tensor) -> torch.Tensor:
    B, C, H, W = u.shape
    dxl, dyl = [float(v) for v in dx.reshape(-1)], [float(v) for v in dy.reshape(-1)]
    P = int(math.ceil(max(max(abs(v) for v in dxl), max(abs(v) for v in dyl)))) + 1
    up = F.pad(u, (P, P, P, P))
    outs = []
    for c in range(C):
        ix, iy = math.floor(dxl[c]), math.floor(dyl[c])
        fx, fy = dxl[c] - ix, dyl[c] - iy
        uc = up[:, c : c + 1]

        def S(a, b):
            return uc[..., P + b : P + b + H, P + a : P + a + W]

        o = (1 - fx) * (1 - fy) * S(ix, iy)
        if fx > 0:
            o = o + fx * (1 - fy) * S(ix + 1, iy)
        if fy > 0:
            o = o + (1 - fx) * fy * S(ix, iy + 1)
        if fx > 0 and fy > 0:
            o = o + fx * fy * S(ix + 1, iy + 1)
        outs.append(o)
    return torch.cat(outs, 1)


def one_sided_means(u: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, scales, sign: float = 1.0):
    """Mean of u over l steps along direction d, for every l in scales (powers of two)."""
    max_l = max(scales)
    assert all(l & (l - 1) == 0 for l in scales), "scales must be powers of two"
    S = _shift(u, sign * cos, sign * sin)  # S_1(x) = u(x + d)
    out = {}
    m = 1
    if 1 in scales:
        out[1] = S
    while m < max_l:
        S = S + _shift(S, sign * m * cos, sign * m * sin)  # S_{2m}(x) = S_m(x) + S_m(x + m d)
        m *= 2
        if m in scales:
            out[m] = S / m
    return out


class CGCP(nn.Module):
    def __init__(
        self,
        K: int = 12,
        prop: str = "lifted",
        scales=(4, 8, 16, 32),
        kappa_reach: float = 4.0,
        learn_kappa: bool = True,
        l_min: float = 12.0,
        beta: float = 2.0,
        tau: float = 0.5,
        eps: float = 1e-3,
        iters: int = 2,
        two_sided: bool = True,
        radius_adaptive: bool = True,
        fixed_reach: float = 16.0,
        refiner_channels: int = 16,
        checkpoint: bool = True,
    ):
        super().__init__()
        self.checkpoint = checkpoint
        self.chunk = 3
        assert prop in ("lifted", "iso")
        self.K, self.prop, self.scales = K, prop, tuple(sorted(scales))
        self.l_min, self.beta, self.tau, self.eps = l_min, beta, tau, eps
        self.iters, self.two_sided, self.radius_adaptive, self.fixed_reach = (
            iters,
            two_sided,
            radius_adaptive,
            fixed_reach,
        )
        log_k = torch.tensor(math.log(kappa_reach))
        if learn_kappa:
            self.log_kappa = nn.Parameter(log_k)
        else:
            self.register_buffer("log_kappa", log_k)
        th = torch.arange(K, dtype=torch.float32) * math.pi / K
        self.register_buffer("cos", torch.cos(th))
        self.register_buffer("sin", torch.sin(th))
        c = refiner_channels
        self.refiner = nn.Sequential(
            nn.Conv2d(5, c, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(c, c, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(c, 1, 1),
        )
        nn.init.zeros_(self.refiner[-1].weight)
        nn.init.zeros_(self.refiner[-1].bias)

    @property
    def kappa(self):
        return self.log_kappa.exp()

    def reach(self, r: torch.Tensor) -> torch.Tensor:
        if not self.radius_adaptive:
            return torch.full_like(r, self.fixed_reach)
        return self.l_min + self.beta * F.softplus((self.kappa * r - self.l_min) / self.beta)

    def scale_weights(self, r: torch.Tensor) -> torch.Tensor:
        ls = torch.tensor(self.scales, dtype=r.dtype, device=r.device).view(1, -1, 1, 1)
        lstar = self.reach(r)
        logits = -((torch.log2(ls) - torch.log2(lstar)) ** 2) / (2 * self.tau**2)
        return torch.softmax(logits, dim=1)

    def _combine(self, Fm, Bm, w):
        C = 0
        for i, l in enumerate(self.scales):
            if self.two_sided:
                Cl = torch.sqrt(Fm[l] * Bm[l] + self.eps) - math.sqrt(self.eps)
            else:
                Cl = 0.5 * (Fm[l] + Bm[l])
            C = C + w[:, i : i + 1] * Cl
        return C

    def support(self, p: torch.Tensor, o: torch.Tensor | None, r: torch.Tensor):
        """Return (C (B, K', H, W) support per orientation channel, u (B, K', H, W))."""
        w = self.scale_weights(r)
        cos, sin = self.cos.to(p.dtype), self.sin.to(p.dtype)
        K, ch = self.K, self.chunk
        if self.prop == "lifted":
            u = p * o
            Cs = []
            for c0 in range(0, K, ch):
                sl = slice(c0, min(K, c0 + ch))
                Fm = one_sided_means(u[:, sl], cos[sl], sin[sl], self.scales, +1.0)
                Bm = one_sided_means(u[:, sl], cos[sl], sin[sl], self.scales, -1.0)
                Cs.append(self._combine(Fm, Bm, w))
            return torch.cat(Cs, 1), u
        Fs = {l: 0 for l in self.scales}
        Bs = {l: 0 for l in self.scales}
        for c0 in range(0, K, ch):
            sl = slice(c0, min(K, c0 + ch))
            up = p.expand(-1, sl.stop - sl.start, -1, -1)
            Fd = one_sided_means(up, cos[sl], sin[sl], self.scales, +1.0)
            Bd = one_sided_means(up, cos[sl], sin[sl], self.scales, -1.0)
            for l in self.scales:
                Fs[l] = Fs[l] + Fd[l].sum(1, keepdim=True)
                Bs[l] = Bs[l] + Bd[l].sum(1, keepdim=True)
        Fm = {l: Fs[l] / K for l in self.scales}
        Bm = {l: Bs[l] / K for l in self.scales}
        return self._combine(Fm, Bm, w), p

    def forward(self, z: torch.Tensor, o: torch.Tensor | None, r: torch.Tensor):
        with torch.autocast(device_type=z.device.type, enabled=False):
            up = lambda t: t.float() if t is not None and t.dtype in (torch.float16, torch.bfloat16) else t
            z, o, r = up(z), up(o), up(r)
            logr = torch.log(r.clamp_min(1e-3))
            outs, C = [], None
            for _ in range(self.iters):
                p = torch.sigmoid(z)
                if (
                    self.checkpoint
                    and torch.is_grad_enabled()
                    and (z.requires_grad or (o is not None and o.requires_grad))
                ):
                    from torch.utils.checkpoint import checkpoint

                    C, u = checkpoint(self.support, p, o, r, use_reentrant=False)
                else:
                    C, u = self.support(p, o, r)
                feats = torch.cat(
                    [z, u.max(1, keepdim=True)[0], C.max(1, keepdim=True)[0], C.mean(1, keepdim=True), logr],
                    1,
                )
                z = z + self.refiner(feats)
                outs.append(z)
        return outs, C
