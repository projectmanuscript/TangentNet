"""Optional biomarkers."""

from __future__ import annotations

import numpy as np

from tangentnet.targets.graph import build_graph


def vessel_density(mask, fov):
    return float((mask > 0)[fov > 0].mean())


def fractal_dimension(mask, fov=None):
    m = (mask > 0) if fov is None else (mask > 0) & (fov > 0)
    if m.sum() < 10:
        return np.nan
    n = 2 ** int(np.floor(np.log2(min(m.shape))))
    m = m[:n, :n]
    sizes, counts = [], []
    s = n // 2
    while s >= 2:
        c = m.reshape(n // s, s, n // s, s).any(axis=(1, 3)).sum()
        sizes.append(s)
        counts.append(max(c, 1))
        s //= 2
    k = np.polyfit(np.log(1.0 / np.array(sizes)), np.log(counts), 1)
    return float(k[0])


def tortuosity_and_branches(mask):
    g = build_graph(mask > 0)
    arcs, chords = [], []
    for b in g.branches:
        p = b.coords.astype(float)
        if len(p) < 10:
            continue
        arc = np.hypot(*np.diff(p, axis=0).T).sum()
        chord = np.hypot(*(p[-1] - p[0]))
        if chord > 0:
            arcs.append(arc)
            chords.append(chord)
    if not arcs:
        return np.nan, 0
    arcs, chords = np.array(arcs), np.array(chords)
    return float(((arcs / chords) * arcs).sum() / arcs.sum()), len(g.branches)


def biomarkers(mask, fov):
    t, nb = tortuosity_and_branches(mask & (fov > 0))
    return dict(
        density=vessel_density(mask, fov),
        fractal_dim=fractal_dimension(mask, fov),
        tortuosity=t,
        branch_count=nb,
    )
