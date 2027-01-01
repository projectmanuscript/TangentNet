"""Synthetic bench v2."""

from __future__ import annotations

import math

import numpy as np
from scipy import ndimage as ndi

from tangentnet.targets.v2 import angle_diff


def _grow_tree(rng, start, direction, r0, fov_c, fov_R, depth_max=8, r_min=0.9, bend=0.0):
    branches = []
    stack = [(np.array(start, float), float(direction), float(r0), -1, 0)]
    while stack:
        p, th, r, parent, depth = stack.pop()
        L = rng.uniform(8, 16) * max(r, 1.0) + rng.uniform(15, 35)
        n = max(int(L / 2.0), 3)
        pts, rs = [p.copy()], [r]
        curv = rng.normal(0, 0.01) + (bend if depth == 0 else 0.0)
        for _ in range(n):
            th += curv + rng.normal(0, 0.04)
            p = p + 2.0 * np.array([math.sin(th), math.cos(th)])
            if np.hypot(*(p - fov_c)) > fov_R - 2:
                break
            pts.append(p.copy())
            rs.append(r)
        bi = len(branches)
        branches.append(dict(pts=np.array(pts), r=np.array(rs), parent=parent, children=[], th_end=th))
        if parent >= 0:
            branches[parent]["children"].append(bi)
        inside = np.hypot(*(p - fov_c)) <= fov_R - 2
        if not inside or depth >= depth_max or r < r_min or len(pts) < 3:
            continue
        if depth >= 3 and rng.random() < 0.2:  # some branches end early
            continue
        a = rng.uniform(0.55, 1.0)  # asymmetry r2/r1
        r1 = r / (1 + a**3) ** (1 / 3)
        r2 = a * r1
        total = math.radians(rng.uniform(60, 90))
        # Murray-style split: the thicker child deviates less
        w = r2**2 / (r1**2 + r2**2)
        sgn = rng.choice([-1, 1])
        stack.append((p.copy(), th + sgn * total * w, r1, bi, depth + 1))
        stack.append((p.copy(), th - sgn * total * (1 - w), r2, bi, depth + 1))
    return branches


def _raster_branch(pts, rs, H, W):
    L, D, A, RR = [], [], [], []
    for i in range(len(pts) - 1):
        a, b = pts[i], pts[i + 1]
        rm = max(rs[i], rs[i + 1]) + 2
        y0 = int(max(0, np.floor(min(a[0], b[0]) - rm)))
        y1 = int(min(H, np.ceil(max(a[0], b[0]) + rm) + 1))
        x0 = int(max(0, np.floor(min(a[1], b[1]) - rm)))
        x1 = int(min(W, np.ceil(max(a[1], b[1]) + rm) + 1))
        if y1 <= y0 or x1 <= x0:
            continue
        yy, xx = np.mgrid[y0:y1, x0:x1]
        d = b - a
        l2 = max(d @ d, 1e-9)
        t = np.clip(((yy - a[0]) * d[0] + (xx - a[1]) * d[1]) / l2, 0, 1)
        dist = np.hypot(yy - (a[0] + t * d[0]), xx - (a[1] + t * d[1]))
        r = rs[i] * (1 - t) + rs[i + 1] * t
        ang = np.mod(math.atan2(d[0], d[1]), np.pi)
        L.append((yy * W + xx).ravel())
        D.append(dist.ravel())
        A.append(np.full(dist.size, ang))
        RR.append(r.ravel())
    if not L:
        return None
    L, D, A, RR = (np.concatenate(v) for v in (L, D, A, RR))
    o = np.lexsort((D, L))
    L, D, A, RR = L[o], D[o], A[o], RR[o]
    first = np.r_[True, L[1:] != L[:-1]]
    L, D, A, RR = L[first], D[first], A[first], RR[first]
    return L // W, L % W, D, A, RR


def _seg_intersections(P, Q):
    out = []
    if len(P) == 0 or len(Q) == 0:
        return out
    if len(P) > 512:
        return [x for i in range(0, len(P), 512) for x in _seg_intersections(P[i : i + 512], Q)]
    p, r = P[:, 0], P[:, 1] - P[:, 0]
    q, s = Q[:, 0], Q[:, 1] - Q[:, 0]
    rxs = r[:, None, 0] * s[None, :, 1] - r[:, None, 1] * s[None, :, 0]
    qp = q[None] - p[:, None]
    t = (qp[..., 0] * s[None, :, 1] - qp[..., 1] * s[None, :, 0]) / np.where(rxs == 0, np.nan, rxs)
    u = (qp[..., 0] * r[:, None, 1] - qp[..., 1] * r[:, None, 0]) / np.where(rxs == 0, np.nan, rxs)
    ok = (t >= 0) & (t <= 1) & (u >= 0) & (u <= 1)
    for i, k in zip(*np.nonzero(ok)):
        pt = p[i] + t[i, k] * r[i]
        a1, a2 = math.atan2(r[i, 0], r[i, 1]), math.atan2(s[k, 0], s[k, 1])
        out.append((pt, float(np.degrees(angle_diff(np.mod(a1, np.pi), np.mod(a2, np.pi))))))
    return out


def make_bench_image(
    seed,
    size=1024,
    fov_diameter=960,
    thin_contrast=1.0,
    noise=0.015,
    nicking=0.3,
    n_blobs=(3, 8),
    n_dots=(5, 15),
    n_exudates=(0, 4),
):
    rng = np.random.default_rng(seed)
    H = W = size
    c = np.array([H / 2, W / 2])
    R = fov_diameter / 2
    yy, xx = np.mgrid[0:H, 0:W]
    fov = (np.hypot(yy - c[0], xx - c[1]) <= R).astype(np.uint8)
    side = rng.choice([-1, 1])
    disc = c + np.array([rng.uniform(-0.05, 0.05) * R, side * 0.45 * R])
    fovea = c + np.array([rng.uniform(-0.05, 0.05) * R, -side * 0.15 * R])
    trees = {}
    for t_i, (name, r0) in enumerate((("artery", rng.uniform(4.5, 5.5)), ("vein", rng.uniform(5.5, 7.0)))):
        br = []
        for arc in (-1, 1):  # superior and inferior arcades
            base = math.pi if side > 0 else 0.0
            th = base + arc * math.radians(rng.uniform(60, 80)) * (-side)
            bend = -arc * (-side) * rng.uniform(0.006, 0.01)  # arcades curve round the fovea
            br += [
                dict(b, tree=name)
                for b in _grow_tree(rng, disc + rng.normal(0, 3, 2), th, r0, c, R, bend=bend)
            ]
        trees[name] = br
    branches = trees["artery"] + trees["vein"]

    vessel = np.zeros((H, W), bool)
    which = np.zeros((H, W), np.int8)
    angs = np.full((H, W, 6), np.nan, np.float32)
    rad = np.zeros((H, W), np.float32)
    cnt = np.zeros((H, W), np.int8)
    darkness = np.zeros((H, W), np.float32)
    for b in branches:
        if len(b["pts"]) < 2:
            continue
        res = _raster_branch(b["pts"], b["r"], H, W)
        if res is None:
            continue
        Ys, Xs, dist, A, Rr = res
        inside = dist <= Rr
        ys, xs, a, r = Ys[inside], Xs[inside], A[inside], Rr[inside]
        vessel[ys, xs] = True
        k = np.minimum(cnt[ys, xs], 5)
        angs[ys, xs, k] = a
        cnt[ys, xs] = k + 1
        rad[ys, xs] = np.maximum(rad[ys, xs], r)
        # appearance: smooth profile, contrast lower for thin vessels
        rr = np.maximum(Rr, 0.5)
        prof = np.clip(1 - (dist / (rr + 0.7)) ** 2, 0, 1)
        base_c = 0.45 if b["tree"] == "vein" else 0.32
        contrast = base_c * np.clip(rr / 3.0, 0.25, 1.0) ** (1.0 / max(thin_contrast, 1e-3))
        np.maximum.at(darkness, (Ys, Xs), (prof * contrast).astype(np.float32))
        which[ys, xs] = np.where(b["tree"] == "vein", 2, np.maximum(which[ys, xs], 1))

    # merge axes within 15 deg, at most 3
    angles = np.full((H, W, 3), np.nan, np.float32)
    multi = np.argwhere(cnt > 1)
    angles[..., 0] = angs[..., 0]
    for y, x in multi:
        out = []
        for a in angs[y, x, : cnt[y, x]]:
            if not any(np.degrees(angle_diff(a, b)) < 15 for b in out):
                out.append(a)
        angles[y, x, : min(3, len(out))] = out[:3]

    junctions = []
    for b in branches:
        if len(b["children"]) == 2 and len(b["pts"]):
            p = b["pts"][-1]
            junctions.append(dict(centroid=[float(p[0]), float(p[1])], kind="bifurcation", angle=None))
    seg = lambda brs: (
        np.concatenate([np.stack([b["pts"][:-1], b["pts"][1:]], 1) for b in brs if len(b["pts"]) > 1])
        if brs
        else np.zeros((0, 2, 2))
    )
    crossings = _seg_intersections(seg(trees["artery"]), seg(trees["vein"]))
    for pt, ang in crossings:
        if np.hypot(*(pt - disc)) > 0.1 * R:  # crossings inside the disc are not scored
            junctions.append(dict(centroid=[float(pt[0]), float(pt[1])], kind="crossing", angle=ang))
    ends = (
        np.array([b["pts"][-1] for b in branches if not b["children"] and len(b["pts"]) > 1])
        .round()
        .astype(int)
    )
    ends = ends.reshape(-1, 2)

    for pt, _ in crossings:
        if rng.random() < nicking:
            m = np.hypot(yy - pt[0], xx - pt[1]) <= rng.uniform(7, 12)
            sel = m & (which == 2)
            darkness[sel] *= 0.25

    # background
    lowf = ndi.gaussian_filter(rng.normal(0, 1, (H, W)), 60)
    lowf = lowf / (np.abs(lowf).max() + 1e-9)
    vign = 1 - 0.35 * (np.hypot(yy - c[0], xx - c[1]) / R) ** 2
    base = np.stack([0.80, 0.38, 0.18])[None, None] * (vign * (1 + 0.12 * lowf))[..., None]
    dd = np.hypot(yy - disc[0], xx - disc[1])
    od = np.clip(1 - dd / (0.09 * R), 0, 1) ** 0.7
    base = base + od[..., None] * np.array([0.25, 0.35, 0.2])[None, None]
    fv = np.exp(-(np.hypot(yy - fovea[0], xx - fovea[1]) ** 2) / (2 * (0.06 * R) ** 2))
    base = base * (1 - 0.3 * fv[..., None])
    img = base * (1 - darkness[..., None] * np.array([0.6, 1.0, 0.9])[None, None])

    # lesions with exact masks
    les_HE, les_MA, les_EX = (np.zeros((H, W), np.uint8) for _ in range(3))
    region = (np.hypot(yy - c[0], xx - c[1]) <= R - 25) & (dd > 0.12 * R)
    pts_ok = np.argwhere(region)

    def place(kind, rmin, rmax):
        p = pts_ok[rng.integers(len(pts_ok))]
        r = rng.uniform(rmin, rmax)
        return np.hypot(yy - p[0], xx - p[1]) <= r

    for _ in range(rng.integers(*n_blobs)):
        m = place("HE", 4, 15)
        les_HE[m] = 1
        img[m] = img[m] * np.array([0.55, 0.45, 0.5])
    for _ in range(rng.integers(*n_dots)):
        m = place("MA", 1, 3)
        les_MA[m] = 1
        img[m] = img[m] * np.array([0.6, 0.5, 0.55])
    for _ in range(rng.integers(*n_exudates)):
        m = place("EX", 3, 10)
        les_EX[m] = 1
        img[m] = img[m] * 0.5 + np.array([0.95, 0.85, 0.35]) * 0.5
    img = img + rng.normal(0, noise, img.shape)
    img = np.clip(img, 0, 1) * fov[..., None]
    rgb = (img * 255).round().astype(np.uint8)
    return dict(
        rgb=rgb,
        fov=fov,
        gt=vessel.astype(np.uint8),
        angles_exact=angles,
        radius_exact=rad,
        junctions_exact=junctions,
        ends_exact=ends,
        les_HE=les_HE,
        les_MA=les_MA,
        les_EX=les_EX,
    )
