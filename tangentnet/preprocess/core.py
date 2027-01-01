"""Preprocessing."""

from __future__ import annotations

import cv2
import numpy as np
from scipy import ndimage as ndi


def fov_from_red(rgb: np.ndarray, frac: float = 0.1, erode: int = 3) -> np.ndarray:
    red = rgb[..., 0].astype(np.float32)
    m = (red > frac * red.max()).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    if n > 1:
        m = (lab == 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))).astype(np.uint8)
    m = ndi.binary_fill_holes(m).astype(np.uint8)
    if erode > 0:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * erode + 1, 2 * erode + 1))
        m = cv2.erode(m, k)
    return m


def fov_diameter(fov: np.ndarray) -> float:
    cols = np.where(fov.any(0))[0]
    if len(cols) == 0:
        raise ValueError("empty FOV mask")
    return float(cols[-1] - cols[0] + 1)


def resample_image(img: np.ndarray, scale: float) -> np.ndarray:
    h, w = img.shape[:2]
    size = (max(1, int(round(w * scale))), max(1, int(round(h * scale))))
    return cv2.resize(img, size, interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC)


def resample_mask(m: np.ndarray, scale: float) -> np.ndarray:
    h, w = m.shape[:2]
    size = (max(1, int(round(w * scale))), max(1, int(round(h * scale))))
    if scale < 1:
        return (cv2.resize(m.astype(np.float32), size, interpolation=cv2.INTER_AREA) >= 0.5).astype(np.uint8)
    return cv2.resize(m.astype(np.uint8), size, interpolation=cv2.INTER_NEAREST)


def normalise_scale(rgb, fov, masks: dict, target: float = 960.0):
    s = target / fov_diameter(fov)
    rgb2 = resample_image(rgb, s)
    fov2 = resample_mask(fov, s)
    out = {k: (resample_mask(v, s) if v is not None else None) for k, v in masks.items()}
    return rgb2, fov2, out, s


def clahe_rgb(rgb: np.ndarray, clip: float = 2.0, tiles: int = 8) -> np.ndarray:
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    lab[..., 0] = cv2.createCLAHE(clipLimit=clip, tileGridSize=(tiles, tiles)).apply(lab[..., 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
