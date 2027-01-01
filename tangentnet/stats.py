"""Statistics."""

from __future__ import annotations

import numpy as np


def bootstrap_diff(A, B, n_boot=10000, seed=0):
    A = np.asarray(A, float).reshape(len(A), -1)
    B = np.asarray(B, float).reshape(len(B), -1)
    assert len(A) == len(B), "models must be scored on the same images"
    keep = ~(np.isnan(A).any(1) | np.isnan(B).any(1))
    A, B = A[keep], B[keep]
    n = len(A)
    if n == 0:
        return dict(diff=np.nan, lo=np.nan, hi=np.nan, p=np.nan, n=0)
    rng = np.random.default_rng(seed)
    obs = A.mean() - B.mean()
    diffs = np.empty(n_boot)
    for b in range(n_boot):
        img = rng.integers(0, n, n)
        sa = rng.integers(0, A.shape[1], A.shape[1])
        sb = rng.integers(0, B.shape[1], B.shape[1])
        diffs[b] = A[img][:, sa].mean() - B[img][:, sb].mean()
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    k = np.sum((diffs == 0) | (np.sign(diffs) == -np.sign(obs))) if obs != 0 else n_boot
    p = min(1.0, 2 * (1 + k) / (n_boot + 1))
    return dict(diff=float(obs), lo=float(lo), hi=float(hi), p=float(p), n=int(n))


def bootstrap_ci_single(A, n_boot=10000, seed=0):
    """Percentile interval of a single model's mean (e.g."""
    A = np.asarray(A, float).reshape(len(A), -1)
    A = A[~np.isnan(A).any(1)]
    rng = np.random.default_rng(seed)
    n = len(A)
    m = np.array(
        [A[rng.integers(0, n, n)][:, rng.integers(0, A.shape[1], A.shape[1])].mean() for _ in range(n_boot)]
    )
    lo, hi = np.percentile(m, [2.5, 97.5])
    return dict(mean=float(A.mean()), lo=float(lo), hi=float(hi), n=int(n))


def holm(pvals, alpha=0.05):
    """Returns (significant flags, adjusted p) in the input order."""
    p = np.asarray(pvals, float)
    m = len(p)
    order = np.argsort(p)
    sig = np.zeros(m, bool)
    for rank, i in enumerate(order):
        if p[i] <= alpha / (m - rank):
            sig[i] = True
        else:
            break
    adj_sorted = np.minimum(1.0, np.maximum.accumulate(p[order] * (m - np.arange(m))))
    adj = np.empty(m)
    adj[order] = adj_sorted
    return sig, adj


def icc_2_1(x, y):
    """ICC(2,1) (Shrout & Fleiss)."""
    Y = np.stack([np.asarray(x, float), np.asarray(y, float)], 1)
    Y = Y[~np.isnan(Y).any(1)]
    n, k = Y.shape
    if n < 2:
        return np.nan
    gm = Y.mean()
    ssr = k * ((Y.mean(1) - gm) ** 2).sum()
    ssc = n * ((Y.mean(0) - gm) ** 2).sum()
    sse = ((Y - gm) ** 2).sum() - ssr - ssc
    msr, msc, mse = ssr / (n - 1), ssc / (k - 1), sse / ((n - 1) * (k - 1))
    den = msr + (k - 1) * mse + k * (msc - mse) / n
    return float((msr - mse) / den) if den > 0 else np.nan
