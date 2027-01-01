"""Failure analysis."""

from __future__ import annotations

import cv2
import numpy as np
from scipy import ndimage as ndi

from tangentnet.targets.graph import build_graph
from tangentnet.targets.v2 import angle_diff, dominant_angle

ERROR_CLASSES = [
    "rim",
    "lesion",
    "parallel_bridge",
    "junction_crossing",
    "junction_bifurcation",
    "trimmed_end",
    "thin_miss",
    "boundary",
    "other",
]


class GTStructure:
    """GT skeleton graph quantities the rules need."""

    def __init__(self, gt, fov):
        self.gt = gt > 0
        self.fov = fov > 0
        G = build_graph(self.gt.astype(np.uint8), min_component=0)
        self.G = G
        H, W = self.gt.shape
        bl = -np.ones((H, W), int)
        for i, b in enumerate(G.branches):
            bl[b.coords[:, 0], b.coords[:, 1]] = i
        defined = bl >= 0
        if defined.any():
            _, (iy, ix) = ndi.distance_transform_edt(~defined, return_indices=True)
            self.branch_of = np.where(self.gt, bl[iy, ix], -1)
            self.branch_any = bl[iy, ix]
        else:
            self.branch_of = self.branch_any = bl
        self.branch_radius = np.array(
            [float(np.median(G.dt[b.coords[:, 0], b.coords[:, 1]])) for b in G.branches]
        )
        self.branch_junc = [
            set(x for x, isj in ((b.src, b.src_is_junction), (b.dst, b.dst_is_junction)) if isj)
            for b in G.branches
        ]
        self.junctions = [
            (j.centroid, j.radius + 3.0, j.kind) for j in G.junctions if j.kind in ("crossing", "bifurcation")
        ]
        ends = np.zeros_like(self.gt)
        if len(G.endpoints):
            ends[G.endpoints[:, 0], G.endpoints[:, 1]] = True
        self.d_end = ndi.distance_transform_edt(~ends) if ends.any() else np.full(self.gt.shape, np.inf)
        edge = self.gt & ~ndi.binary_erosion(self.gt)
        self.d_edge = ndi.distance_transform_edt(~edge) if edge.any() else np.full(self.gt.shape, np.inf)
        self.d_rim = ndi.distance_transform_edt(np.pad(self.fov, 1))[1:-1, 1:-1]


def _components(mask):
    n, lab, st, cen = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    order = np.argsort(-st[1:, cv2.CC_STAT_AREA]) + 1
    return [(lab == i, int(st[i, cv2.CC_STAT_AREA]), cen[i][::-1]) for i in order]


def classify_component(comp, kind, centroid, S: GTStructure, lesion=None):
    pix = comp
    if (S.d_rim[pix] <= 15).mean() >= 0.5:
        return "rim"
    if lesion is not None and (pix & ndi.binary_dilation(lesion > 0, iterations=5)).any():
        return "lesion"
    if kind == "FP":
        ring = ndi.binary_dilation(pix, np.ones((3, 3))) & S.gt
        ids = sorted(set(S.branch_of[ring].tolist()) - {-1})
        for a in range(len(ids)):
            for b in range(a + 1, len(ids)):
                if not (S.branch_junc[ids[a]] & S.branch_junc[ids[b]]):
                    return "parallel_bridge"
    cy, cx = centroid
    for c, R, jk in S.junctions:
        if np.hypot(cy - c[0], cx - c[1]) <= R:
            return f"junction_{jk}"
    if kind == "FN":
        if S.d_end[pix].min() <= 16:
            return "trimmed_end"
        ids = S.branch_any[pix]
        ids = ids[ids >= 0]
        if len(ids) and S.branch_radius[np.bincount(ids).argmax()] < 1.5:
            return "thin_miss"
    if (S.d_edge[pix] <= 2).mean() >= 0.8:
        return "boundary"
    return "other"


def error_types(pred, gt, fov, lesion=None, top=None, S: GTStructure | None = None):
    """Returns a list of dicts (kind FP/FN, size, class), largest first."""
    f = fov > 0
    P, G = (pred > 0) & f, (gt > 0) & f
    S = S or GTStructure(G, f)
    comps = [(c, "FP", s, cen) for c, s, cen in _components(P & ~G)] + [
        (c, "FN", s, cen) for c, s, cen in _components(G & ~P)
    ]
    comps.sort(key=lambda t: -t[2])
    if top:
        comps = comps[:top]
    return [dict(kind=k, size=s, cls=classify_component(c, k, cen, S, lesion)) for c, k, s, cen in comps]


def haemorrhage_patterns(o, he_mask, min_req=4.0):
    phi, _ = dominant_angle(o)
    strength = o.max(0)
    n, lab, st, cen = cv2.connectedComponentsWithStats((he_mask > 0).astype(np.uint8), connectivity=8)
    out = []
    for i in range(1, n):
        area = st[i, cv2.CC_STAT_AREA]
        req = float(np.sqrt(area / np.pi))
        if req < min_req:
            continue
        m = ndi.binary_erosion(lab == i)
        if not m.any():
            continue
        cy, cx = cen[i][1], cen[i][0]
        yy, xx = np.nonzero(m)
        psi = np.mod(np.arctan2(yy - cy, xx - cx), np.pi)
        delta = np.degrees(angle_diff(phi[yy, xx], psi))
        s = float(np.median(strength[yy, xx]))
        dmed = float(np.median(delta))
        if s < 0.3:
            pat = "diffuse"
        elif dmed < 30:
            pat = "radial"
        elif dmed > 60:
            pat = "ring"
        else:
            pat = "mixed"
        out.append(
            dict(
                label=i,
                eq_radius=req,
                centroid=(float(cy), float(cx)),
                median_strength=s,
                median_delta_deg=dmed,
                pattern=pat,
            )
        )
    return out
