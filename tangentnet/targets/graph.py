"""Skeleton graph of a binary vessel mask."""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np
from scipy import ndimage as ndi
from skimage.morphology import skeletonize

try:
    import skan
except ImportError as e:  # pragma: no cover
    raise ImportError("skan is required (pip install skan)") from e


def remove_small_components(mask: np.ndarray, min_size: int = 20) -> np.ndarray:
    m = (mask > 0).astype(np.uint8)
    if min_size <= 0 or m.sum() == 0:
        return m
    n, lab, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    keep = np.zeros(n, bool)
    keep[1:] = st[1:, cv2.CC_STAT_AREA] >= min_size
    return keep[lab].astype(np.uint8)


@dataclass
class Branch:
    coords: np.ndarray  # (n, 2) ordered (y, x) skeleton pixels
    src: int
    dst: int
    src_is_junction: bool
    dst_is_junction: bool


@dataclass
class Junction:
    pixels: np.ndarray  # (m, 2) skeleton pixels in the cluster
    centroid: np.ndarray  # (2,) y, x
    radius: float
    branches: list = field(default_factory=list)  # indices of incident (external) branches

    @property
    def degree(self) -> int:
        return len(self.branches)

    @property
    def kind(self) -> str:
        if self.degree >= 4:
            return "crossing"
        if self.degree == 3:
            return "bifurcation"
        return "other"


@dataclass
class SkeletonGraph:
    mask: np.ndarray
    skeleton: np.ndarray
    dt: np.ndarray
    branches: list
    junctions: list
    endpoints: np.ndarray


def _pixel_degree(skel: np.ndarray) -> np.ndarray:
    k = np.ones((3, 3), np.uint8)
    k[1, 1] = 0
    nb = ndi.convolve(skel.astype(np.uint8), k, mode="constant")
    return nb * (skel > 0)


def _skan_paths(skel: np.ndarray):
    if skel.sum() == 0:
        return []
    S = skan.Skeleton(skel.astype(bool))
    coords = S.coordinates.astype(int)
    return [coords[np.asarray(p)] for p in S.paths_list()]


def _prune_spurs(skel: np.ndarray, dt: np.ndarray, spur_factor: float, spur_min: float) -> np.ndarray:
    skel = skel.copy()
    deg = _pixel_degree(skel)
    for path in _skan_paths(skel):
        if len(path) < 2:
            continue
        d0, d1 = deg[tuple(path[0])], deg[tuple(path[-1])]
        if d0 >= 3 and d1 == 1:
            j, spur = path[0], path[1:]
        elif d1 >= 3 and d0 == 1:
            j, spur = path[-1], path[:-1]
        else:
            continue
        length = np.sum(np.hypot(*np.diff(path, axis=0).T))
        if length < max(spur_factor * dt[tuple(j)], spur_min):
            skel[spur[:, 0], spur[:, 1]] = 0
    # removing pixels can leave 2x2 blobs; re-thin
    return skeletonize(skel > 0).astype(np.uint8)


def build_graph(
    mask: np.ndarray,
    min_component: int = 20,
    spur_factor: float = 2.0,
    spur_min: float = 4.0,
    merge_factor: float = 2.0,
    merge_min: float = 4.0,
    prune_passes: int = 2,
) -> SkeletonGraph:
    Y = remove_small_components(mask, min_component)
    dt = ndi.distance_transform_edt(Y)
    skel = skeletonize(Y > 0).astype(np.uint8)
    for _ in range(prune_passes):
        skel = _prune_spurs(skel, dt, spur_factor, spur_min)

    deg = _pixel_degree(skel)
    jpix = (deg >= 3) & (skel > 0)
    # adjacent degree>=3 pixels form one cluster
    nlab, jlab = cv2.connectedComponents(jpix.astype(np.uint8), connectivity=8)
    clusters = list(range(1, nlab))

    # union-find over clusters for merging through short branches
    parent = {c: c for c in clusters}

    def find(c):
        while parent[c] != c:
            parent[c] = parent[parent[c]]
            c = parent[c]
        return c

    paths = _skan_paths(skel)

    def end_cluster(pt):
        y, x = pt
        if jlab[y, x] > 0:
            return int(jlab[y, x])
        return 0

    raw = []
    for p in paths:
        if len(p) < 2:
            continue
        c0, c1 = end_cluster(p[0]), end_cluster(p[-1])
        length = float(np.sum(np.hypot(*np.diff(p, axis=0).T)))
        raw.append((p, c0, c1, length))
        if c0 and c1 and c0 != c1:
            r = max(dt[tuple(p[0])], dt[tuple(p[-1])])
            if length < max(merge_factor * r, merge_min):
                parent[find(c0)] = find(c1)

    # build junction objects
    roots = sorted({find(c) for c in clusters})
    root_index = {r: i for i, r in enumerate(roots)}
    members = {i: [] for i in range(len(roots))}
    for c in clusters:
        members[root_index[find(c)]].append(c)
    junctions = []
    for i in range(len(roots)):
        pix = np.argwhere(np.isin(jlab, members[i]))
        junctions.append(
            Junction(pixels=pix, centroid=pix.mean(0), radius=float(dt[pix[:, 0], pix[:, 1]].max()))
        )

    def jid(c):
        return root_index[find(c)] if c else None

    branches = []
    internal_pix = []
    for p, c0, c1, length in raw:
        j0, j1 = jid(c0), jid(c1)
        if j0 is not None and j0 == j1:
            r = max(dt[tuple(p[0])], dt[tuple(p[-1])])
            if length < max(merge_factor * r, merge_min) or len(p) <= 3:
                internal_pix.append(p)
                continue
        b = Branch(
            coords=p,
            src=j0 if j0 is not None else -1,
            dst=j1 if j1 is not None else -1,
            src_is_junction=j0 is not None,
            dst_is_junction=j1 is not None,
        )
        bi = len(branches)
        branches.append(b)
        if j0 is not None:
            junctions[j0].branches.append(bi)
        if j1 is not None and j1 != j0:
            junctions[j1].branches.append(bi)
        elif j1 is not None and j1 == j0:
            junctions[j1].branches.append(bi)
    for p in internal_pix:
        for j in junctions:
            if len(j.pixels) and np.any(np.all(j.pixels == p[0], axis=1)):
                j.pixels = np.unique(np.vstack([j.pixels, p]), axis=0)
                j.centroid = j.pixels.mean(0)
                j.radius = float(dt[j.pixels[:, 0], j.pixels[:, 1]].max())
                break

    endpoints = np.argwhere((deg == 1) & (skel > 0))
    return SkeletonGraph(
        mask=Y, skeleton=skel, dt=dt, branches=branches, junctions=junctions, endpoints=endpoints
    )


def endpoints_inside_fov(endpoints: np.ndarray, fov: np.ndarray | None, margin: float = 10) -> np.ndarray:
    if fov is None or len(endpoints) == 0:
        return endpoints
    d = ndi.distance_transform_edt(fov > 0)
    keep = d[endpoints[:, 0], endpoints[:, 1]] > margin
    return endpoints[keep]
