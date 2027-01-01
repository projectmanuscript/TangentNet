from __future__ import annotations

import numpy as np
import torch
from skimage.feature import hessian_matrix, hessian_matrix_eigvals

from tangentnet.cgcp.propagation import CGCP

SIGMAS = (1.0, 1.5, 2.0, 3.0, 4.0)
K = 12  # orientation bins, as in TangentNet


def support_map(p, o, r):
    op = CGCP(prop="lifted", K=K, learn_kappa=False, two_sided=True, radius_adaptive=True)
    with torch.no_grad():
        C, _ = op.support(
            torch.from_numpy(p.astype(np.float32))[None, None],
            torch.from_numpy(o.astype(np.float32))[None],
            torch.from_numpy(np.maximum(r, 0.5).astype(np.float32))[None, None],
        )
    return C[0].max(0)[0].numpy()


def hessian_field(c, fov):
    """Ridge strength v, vessel direction theta (along the vessel, image x right / y down) and best sigma."""
    inv = 255.0 - c
    best = np.zeros(c.shape, np.float32)
    ang = np.zeros(c.shape, np.float32)
    sig = np.ones(c.shape, np.float32)
    for s in SIGMAS:
        H = hessian_matrix(inv, sigma=s, order="rc", use_gaussian_derivatives=False)
        l1, l2 = hessian_matrix_eigvals(H)
        v = (s**2) * np.maximum(-l2, 0) * np.exp(-((np.abs(l1) / (np.abs(l2) + 1e-6)) ** 2) / (2 * 0.5**2))
        theta = 0.5 * np.arctan2(2 * H[1], H[2] - H[0])
        upd = v > best
        best[upd], ang[upd], sig[upd] = v[upd], theta[upd], s
    return best * fov, ang, sig
