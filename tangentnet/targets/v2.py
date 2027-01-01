"""Free multi-orientation and calibre targets from a binary mask."""

from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi

from tangentnet.targets.graph import build_graph, endpoints_inside_fov


def kappa_target(K: int) -> float:
    return float(np.log(2.0) / (1.0 - np.cos(2.0 * np.pi / K)))


def bin_centres(K: int) -> np.ndarray:
    return np.arange(K) * np.pi / K


def render_bins(angles: np.ndarray, K: int = 12, kappa: float | None = None) -> np.ndarray:
    """o*_k(x) = max_j exp(kappa [cos 2(theta_k - phi_j(x)) - 1])."""
    kappa = kappa_target(K) if kappa is None else kappa
    th = bin_centres(K).reshape((K,) + (1,) * angles.ndim)
    a = angles[None]
    val = np.exp(kappa * (np.cos(2.0 * (th - a)) - 1.0))
    val = np.where(np.isnan(a), 0.0, val)
    return val.max(axis=-1).astype(np.float32)


def angle_diff(a, b):
    d = np.abs(np.mod(a - b, np.pi))
    return np.minimum(d, np.pi - d)


def _smooth_path_tangent(coords: np.ndarray, sigma: float) -> np.ndarray:
    n = len(coords)
    if n < 2:
        return np.full(n, np.nan)
    y, x = coords[:, 0].astype(float), coords[:, 1].astype(float)
    step = np.hypot(np.diff(y), np.diff(x))
    s = np.concatenate([[0.0], np.cumsum(step)])
    L = s[-1]
    m = max(int(np.ceil(L)) + 1, 2)
    su = np.linspace(0.0, L, m)
    yu, xu = np.interp(su, s, y), np.interp(su, s, x)
    if sigma > 0 and m > 2:
        yu = ndi.gaussian_filter1d(yu, sigma * (m - 1) / max(L, 1e-9), mode="nearest")
        xu = ndi.gaussian_filter1d(xu, sigma * (m - 1) / max(L, 1e-9), mode="nearest")
    dy, dx = np.gradient(yu), np.gradient(xu)
    th_u = np.mod(np.arctan2(dy, dx), np.pi)
    c, sn = np.cos(2 * th_u), np.sin(2 * th_u)
    ci, si = np.interp(s, su, c), np.interp(s, su, sn)
    return np.mod(0.5 * np.arctan2(si, ci), np.pi)


def _merge_axes(axes, weights, merge_deg: float, max_axes: int):
    order = np.argsort(-np.asarray(weights))
    out, ow = [], []
    for i in order:
        a = axes[i]
        for j, b in enumerate(out):
            if np.degrees(angle_diff(a, b)) < merge_deg:
                v = ow[j] * np.exp(2j * b) + weights[i] * np.exp(2j * a)
                out[j] = np.mod(0.5 * np.angle(v), np.pi)
                ow[j] += weights[i]
                break
        else:
            out.append(a)
            ow.append(weights[i])
    return out[:max_axes]


def compute_targets_v2(mask: np.ndarray, fov: np.ndarray | None = None, cfg: dict | None = None) -> dict:
    c = dict(
        min_component=20,
        spur_factor=2.0,
        spur_min=4.0,
        merge_factor=2.0,
        merge_min=4.0,
        arc_sigma=4.0,
        junction_margin=2.0,
        junction_disc_extra=3.0,
        axis_sample_extra=2.0,
        axis_merge_deg=15.0,
        max_axes=3,
        radius_clamp=0.30,
        ambiguity_cv=0.35,
        radius_band_weight=0.25,
        endpoint_fov_margin=10,
        dt_offset=0.25,
        radius_smooth_sigma=3.0,
    )
    if cfg:
        c.update({k: v for k, v in cfg.items() if k in c})

    G = build_graph(
        mask, c["min_component"], c["spur_factor"], c["spur_min"], c["merge_factor"], c["merge_min"]
    )
    Y, skel, dt = G.mask, G.skeleton, G.dt
    H, W = Y.shape
    theta_sk = np.full((H, W), np.nan)
    r_sk = np.zeros((H, W))
    amb_sk = np.zeros((H, W), bool)
    is_end = np.zeros((H, W), bool)
    if len(G.endpoints):
        is_end[G.endpoints[:, 0], G.endpoints[:, 1]] = True

    jpix_all = np.zeros((H, W), bool)
    for j in G.junctions:
        jpix_all[j.pixels[:, 0], j.pixels[:, 1]] = True
    d_to_junc = ndi.distance_transform_edt(~jpix_all) if jpix_all.any() else np.full((H, W), np.inf)
    jmaxdt = max((j.radius for j in G.junctions), default=0.0)

    branch_theta = []
    branch_r = []
    for b in G.branches:
        p = b.coords
        th = _smooth_path_tangent(p, c["arc_sigma"])
        d = np.maximum(dt[p[:, 0], p[:, 1]] - c["dt_offset"], 0.5)
        near_j = (
            d_to_junc[p[:, 0], p[:, 1]] <= (jmaxdt + c["junction_margin"])
            if jpix_all.any()
            else np.zeros(len(p), bool)
        )
        ends = [k for k in (0, len(p) - 1) if is_end[tuple(p[k])]]
        near_e = np.zeros(len(p), bool)
        for k in ends:
            near_e |= np.hypot(*(p - p[k]).T) <= d[k] + 1.0
        keep = ~(near_j | near_e)
        dd = d[keep] if keep.sum() >= 1 else d
        rb = float(np.median(dd))
        cv = float(np.std(dd) / max(np.mean(dd), 1e-9))
        lo, hi = (1 - c["radius_clamp"]) * rb, (1 + c["radius_clamp"]) * rb
        if c["radius_smooth_sigma"] > 0 and len(d) > 2:
            d_s = ndi.gaussian_filter1d(d.astype(float), c["radius_smooth_sigma"], mode="nearest")
        else:
            d_s = d
        r_loc = np.clip(d_s, lo, hi)
        theta_sk[p[:, 0], p[:, 1]] = th
        r_sk[p[:, 0], p[:, 1]] = r_loc
        amb_sk[p[:, 0], p[:, 1]] = cv > c["ambiguity_cv"]
        branch_theta.append(th)
        branch_r.append(rb)
    for j in G.junctions:
        r_sk[j.pixels[:, 0], j.pixels[:, 1]] = np.maximum(
            dt[j.pixels[:, 0], j.pixels[:, 1]] - c["dt_offset"], 0.5
        )
    defined = ~np.isnan(theta_sk) | jpix_all
    if not defined.any():
        z = np.zeros((H, W), np.float32)
        return dict(
            vessel=Y.astype(np.uint8),
            angles=np.full((H, W, 3), np.nan, np.float32),
            radius=z,
            w_o=Y.astype(np.float32),
            w_r=Y.astype(np.float32),
            junction_disc=z.astype(bool),
            skeleton=skel,
            endpoints=np.zeros((0, 2), int),
            junctions=[],
        )

    # step 6: every pixel inherits from its nearest skeleton pixel
    _, (iy, ix) = ndi.distance_transform_edt(~defined, return_indices=True)
    theta_near = theta_sk[iy, ix]
    r_near = r_sk[iy, ix]
    amb_near = amb_sk[iy, ix]

    angles = np.full((H, W, 3), np.nan)
    angles[..., 0] = np.where(Y > 0, theta_near, np.nan)

    # junction discs: all incident axes sampled R+2 px out
    jdisc = np.zeros((H, W), bool)
    yy, xx = np.mgrid[0:H, 0:W]
    junction_info = []
    for j in G.junctions:
        R = j.radius + c["junction_disc_extra"]
        cy, cx = j.centroid
        axes, wts = [], []
        for bi in j.branches:
            p, th = G.branches[bi].coords, branch_theta[bi]
            dist = np.hypot(p[:, 0] - cy, p[:, 1] - cx)
            target = R + c["axis_sample_extra"]
            far = np.where(dist >= target)[0]
            k = far[np.argmin(dist[far])] if len(far) else int(np.argmax(dist))
            if not np.isnan(th[k]):
                axes.append(th[k])
                wts.append(branch_r[bi])
        merged = _merge_axes(axes, wts, c["axis_merge_deg"], c["max_axes"]) if axes else []
        y0, y1 = int(max(0, np.floor(cy - R))), int(min(H, np.ceil(cy + R) + 1))
        x0, x1 = int(max(0, np.floor(cx - R))), int(min(W, np.ceil(cx + R) + 1))
        disc = np.zeros((H, W), bool)
        disc[y0:y1, x0:x1] = np.hypot(yy[y0:y1, x0:x1] - cy, xx[y0:y1, x0:x1] - cx) <= R
        jdisc |= disc
        inside = disc & (Y > 0)
        if merged:
            for a_i in range(3):
                angles[..., a_i][inside] = merged[a_i] if a_i < len(merged) else np.nan
        junction_info.append(
            dict(centroid=j.centroid.copy(), kind=j.kind, degree=j.degree, radius=j.radius, axes=merged)
        )

    # step 8: weights and the radius band
    d_out = ndi.distance_transform_edt(Y == 0)
    band = (Y == 0) & (d_out <= 2.0 * r_near + 4.0)
    radius = np.where((Y > 0) | band, r_near, 0.0)
    w_o = (Y > 0).astype(np.float32)
    w_r = np.where(Y > 0, 1.0, np.where(band, c["radius_band_weight"], 0.0))
    w_r[jdisc] = 0.0
    w_r[amb_near & ((Y > 0) | band)] = 0.0

    ends = endpoints_inside_fov(G.endpoints, fov, c["endpoint_fov_margin"])
    return dict(
        vessel=Y.astype(np.uint8),
        angles=angles.astype(np.float32),
        radius=radius.astype(np.float32),
        w_o=w_o,
        w_r=w_r.astype(np.float32),
        junction_disc=jdisc,
        skeleton=skel.astype(np.uint8),
        endpoints=ends,
        junctions=junction_info,
    )


def dominant_angle(o: np.ndarray, K: int | None = None) -> np.ndarray:
    K = o.shape[0] if K is None else K
    th = bin_centres(K).reshape((K,) + (1,) * (o.ndim - 1))
    z = (o * np.exp(2j * th)).sum(0)
    return np.mod(0.5 * np.angle(z), np.pi), np.abs(z)
