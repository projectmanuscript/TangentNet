"""Shared topology helpers for the metrics."""

import numpy as np
from scipy import ndimage as ndi

MERGE_PX = 12


def topology_fov(fov, erode_px=10):
    if erode_px <= 0:
        return fov > 0
    return ndi.distance_transform_edt(np.pad(fov > 0, 1))[1:-1, 1:-1] > erode_px


def merge_junctions(junctions, dist=MERGE_PX):
    if not junctions:
        return []
    c = np.array([np.asarray(j["centroid"], float)[:2] for j in junctions])
    lab = -np.ones(len(c), int)
    for i in range(len(c)):  # single-linkage clusters
        if lab[i] >= 0:
            continue
        lab[i] = i
        stack = [i]
        while stack:
            k = stack.pop()
            near = np.nonzero((lab < 0) & (np.hypot(*(c - c[k]).T) < dist))[0]
            lab[near] = i
            stack += list(near)
    out = []
    for g in np.unique(lab):
        idx = np.nonzero(lab == g)[0]
        kinds = [junctions[i]["kind"] for i in idx]
        kind = "crossing" if "crossing" in kinds else "bifurcation"
        out.append(dict(centroid=c[idx].mean(axis=0), kind=kind, members=len(idx)))
    return out
