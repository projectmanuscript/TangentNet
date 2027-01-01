"""Cached cohorts, patch sampling and augmentation that keeps the orientation targets exact."""

from __future__ import annotations

import json
import math
import os

import cv2
import numpy as np
import torch
from skimage.morphology import skeletonize

from tangentnet.preprocess.core import clahe_rgb
from tangentnet.targets.v2 import render_bins

MEAN, STD = 0.5, 0.25


def load_index(cache_dir):
    with open(os.path.join(cache_dir, "index.json")) as f:
        return json.load(f)


def load_record(cache_dir, rid):
    z = np.load(os.path.join(cache_dir, f"{rid}.npz"), allow_pickle=False)
    d = {k: z[k] for k in z.files}
    for k in [k for k in d if k.endswith("_json")]:
        d[k[:-5]] = json.loads(str(d.pop(k)))
    return d


def save_record(cache_dir, rid, d):
    d = dict(d)
    if "junctions" in d:
        d["junctions_json"] = np.array(json.dumps(d.pop("junctions")))
    os.makedirs(cache_dir, exist_ok=True)
    np.savez_compressed(os.path.join(cache_dir, f"{rid}.npz"), **d)


def prepare_input(rgb_uint8):
    return clahe_rgb(rgb_uint8).astype(np.float32) / 255.0


def to_tensor_input(img01):
    return torch.from_numpy(((img01 - MEAN) / STD).transpose(2, 0, 1).copy()).float()


def rotate_angles(angles, a_deg, hflip, vflip):
    """Angle maps follow the geometric transform."""
    t = angles - math.radians(a_deg)
    if hflip:
        t = math.pi - t
    if vflip:
        t = -t
    return np.mod(t, math.pi)


def affine_for_patch(cy, cx, a_deg, scale, P):
    M = cv2.getRotationMatrix2D((float(cx), float(cy)), a_deg, scale)
    M[0, 2] += P / 2.0 - cx
    M[1, 2] += P / 2.0 - cy
    return M


def warp(arr, M, P, interp):
    return cv2.warpAffine(arr, M, (P, P), flags=interp, borderMode=cv2.BORDER_CONSTANT, borderValue=0)


def warp_record(rec, M, P, hflip, vflip, a_deg, scale):
    """Warp image and targets of one record to a PxP patch with affine M, then flip."""
    out = {}
    out["img"] = warp(rec["img"], M, P, cv2.INTER_LINEAR)
    for k in ("fov", "vessel", "w_o", "w_r"):
        out[k] = warp(rec[k].astype(np.float32), M, P, cv2.INTER_NEAREST)
    out["radius"] = warp(rec["radius"].astype(np.float32), M, P, cv2.INTER_NEAREST) * scale
    ang = rec["angles"].astype(np.float32)
    nan = np.isnan(ang)
    ang_w = warp(np.where(nan, 0, ang), M, P, cv2.INTER_NEAREST)
    valid = warp((~nan).astype(np.float32), M, P, cv2.INTER_NEAREST) > 0.5
    ang_w = np.where(valid, ang_w, np.nan)
    for k in out:
        a = out[k]
        if hflip:
            a = a[:, ::-1]
        if vflip:
            a = a[::-1]
        out[k] = np.ascontiguousarray(a)
    v = ang_w
    if hflip:
        v = v[:, ::-1]
    if vflip:
        v = v[::-1]
    out["angles"] = rotate_angles(np.ascontiguousarray(v), a_deg, hflip, vflip)
    return out


def photometric(img, rng):
    img = img * rng.uniform(0.8, 1.2, size=3)[None, None]
    img = np.clip(img, 0, 1) ** rng.uniform(0.75, 1.35)
    if rng.random() < 0.3:
        img = cv2.GaussianBlur(img, (0, 0), rng.uniform(0.3, 1.2))
    if rng.random() < 0.3:
        img = img + rng.normal(0, rng.uniform(0.005, 0.03), img.shape)
    return np.clip(img, 0, 1).astype(np.float32)


def batch_from_patch(p, K):
    """numpy patch dict -> tensors used by the loss."""
    vessel = (p["vessel"] > 0.5).astype(np.float32)
    skel = skeletonize(vessel > 0).astype(np.uint8)
    tube = cv2.dilate(skel, np.ones((3, 3), np.uint8))
    o_star = render_bins(p["angles"], K)
    theta = p["angles"][..., 0]
    T = lambda a: torch.from_numpy(np.ascontiguousarray(a, dtype=np.float32))[None]
    return dict(
        image=to_tensor_input(p["img"]),
        vessel=T(vessel),
        fov=T(p["fov"] > 0.5),
        o_star=torch.from_numpy(o_star),
        theta=T(theta),
        radius=T(p["radius"]),
        w_o=T(p["w_o"]),
        w_r=T(p["w_r"]),
        skel_tube=T(tube),
    )


class PatchDataset(torch.utils.data.Dataset):
    """Infinite-style dataset indexed by the global sample number (iteration * batch + b)."""

    def __init__(
        self, cache_dir, ids, patch=384, K=12, seed=0, augment=True, vessel_share=0.5, preload=False
    ):
        self.cache_dir, self.ids, self.P, self.K = cache_dir, list(ids), patch, K
        self.seed, self.augment, self.vessel_share = seed, augment, vessel_share
        self._mem = {}
        if preload:
            for rid in self.ids:
                self._get(rid)

    def _get(self, rid):
        if rid in self._mem:
            return self._mem[rid]
        d = load_record(self.cache_dir, rid)
        rec = dict(
            img=prepare_input(d["rgb"]),
            fov=d["fov"],
            vessel=d["vessel"],
            angles=d["angles"],
            radius=d["radius"],
            w_o=d["w_o"],
            w_r=d["w_r"],
            skeleton=d["skeleton"],
        )
        rec["skel_pts"] = np.argwhere(rec["skeleton"] > 0)
        rec["fov_pts"] = np.argwhere(rec["fov"] > 0)
        if len(self._mem) < 64:
            self._mem[rid] = rec
        return rec

    def __len__(self):
        return 10**9

    def __getitem__(self, idx):
        rng = np.random.default_rng([self.seed, int(idx)])
        rid = self.ids[rng.integers(len(self.ids))]
        rec = self._get(rid)
        pts = (
            rec["skel_pts"] if (rng.random() < self.vessel_share and len(rec["skel_pts"])) else rec["fov_pts"]
        )
        cy, cx = pts[rng.integers(len(pts))]
        if self.augment:
            a = float(rng.uniform(0, 360))
            s = float(rng.uniform(0.85, 1.15))
            hf, vf = bool(rng.random() < 0.5), bool(rng.random() < 0.5)
        else:
            a, s, hf, vf = 0.0, 1.0, False, False
        M = affine_for_patch(cy, cx, a, s, self.P)
        p = warp_record(rec, M, self.P, hf, vf, a, s)
        if self.augment:
            p["img"] = photometric(p["img"], rng)
        return batch_from_patch(p, self.K)


class SampleRange(torch.utils.data.Sampler):
    def __init__(self, start, stop):
        self.start, self.stop = start, stop

    def __iter__(self):
        return iter(range(self.start, self.stop))

    def __len__(self):
        return self.stop - self.start
