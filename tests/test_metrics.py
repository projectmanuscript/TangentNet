import numpy as np
from skimage.morphology import skeletonize

from tangentnet.metrics import (
    auc_scores,
    betti,
    betti_errors,
    build_gt_cache,
    cldice,
    extension,
    pooled_f1_threshold,
    recall_zones,
    windows,
    window_betti,
    dilate_px,
)


def test_betti_counts():
    ring = np.zeros((40, 40), bool)
    yy, xx = np.mgrid[0:40, 0:40]
    d = np.hypot(yy - 20, xx - 20)
    ring[(d >= 8) & (d <= 11)] = True
    assert betti(ring) == (1, 1)
    two = np.zeros((40, 40), bool)
    two[5:8, 5:30] = True
    two[20:23, 5:30] = True
    assert betti(two) == (2, 0)


def test_cldice_perfect_and_broken():
    m = np.zeros((64, 64), bool)
    m[30:34, 5:60] = True
    reg = np.ones_like(m)
    assert abs(cldice(m, m, reg) - 1) < 1e-9
    b = m.copy()
    b[:, 30:40] = False
    assert cldice(b, m, reg) < 1


def test_signed_betti1_bridges():
    """Two parallel lines 6 px apart."""
    H = W = 128
    gt = np.zeros((H, W), bool)
    gt[60:62, 10:118] = True
    gt[68:70, 10:118] = True
    pred = gt.copy()
    pred[60:70, 50:52] = True
    pred[60:70, 70:72] = True
    region = np.ones((H, W), bool)
    wins = windows(region)
    gtc = dict(region=region, wins=np.array(wins), gt_betti=window_betti(gt, region, wins))
    pb = window_betti(pred, region, wins)
    d1 = pb[:, 1] - gtc["gt_betti"][:, 1]
    both = [i for i, (y, x) in enumerate(wins) if y <= 60 and y + 64 >= 70 and x <= 50 and x + 64 >= 72]
    assert both and all(d1[i] == 1 for i in both)
    e = betti_errors(pred, gtc)
    assert abs(e["betti1_excess"] + e["betti1_missing"] - e["betti1_err"]) < 1e-12
    assert e["betti1_missing"] == 0 and e["betti1_excess"] > 0


def test_extension_split_by_observer2():
    """Observer 1 = tree minus one thin branch, observer 2 = full tree, prediction = full tree."""
    H = W = 160
    trunk = np.zeros((H, W), bool)
    trunk[78:83, 10:150] = True
    branch = np.zeros((H, W), bool)
    for k in range(60):
        branch[80 - k, 80 + k // 3 : 80 + k // 3 + 2] = True
    full = trunk | branch
    region = np.ones((H, W), bool)
    ps = skeletonize(full)
    out = extension(ps, dilate_px(trunk, 3), region, dilate_px(full, 3))
    E = out["extension_px"]
    branch_len = (ps & ~dilate_px(trunk, 3)).sum()
    assert E == branch_len and E > 40
    assert out["ext_obs2_px"] == E and out["ext_none_px"] == 0 and out["ext_obs2_ratio"] == 1.0


def test_recall_zones_perfect():
    gt = np.zeros((100, 100), bool)
    gt[48:52, 5:95] = True
    les = np.zeros_like(gt)
    les[40:60, 40:55] = True
    les[0:3, 0:3] = True
    out = recall_zones(gt, skeletonize(gt), les, np.ones_like(gt))
    for z in ("under", "near", "far"):
        assert out[f"recall_{z}"] == 1.0


def test_auc_and_ap():
    s = np.array([0.1, 0.4, 0.35, 0.8])
    y = np.array([0, 0, 1, 1], bool)
    auc, ap = auc_scores(s, y)
    assert abs(auc - 0.75) < 1e-9
    assert abs(ap - (0.5 * 1 + 0.5 * 2 / 3)) < 1e-9


def test_pooled_threshold():
    pos = np.zeros(100)
    neg = np.zeros(100)
    pos[70:] = 10
    neg[:40] = 10
    thr, f1 = pooled_f1_threshold(pos, neg)
    assert 0.4 <= thr <= 0.7 and f1 == 1.0


def test_gt_cache_and_compute_all(tiny_cache):
    from tangentnet.data import load_record
    from tangentnet.metrics import compute_all

    rec = load_record(tiny_cache, "img0")
    c = build_gt_cache(rec)
    row, ex = compute_all(rec["gt"].astype(np.float32), 0.5, c)
    assert row["F1"] == 1.0 and row["clDice"] == 1.0 and row["betti0_err"] == 0 and row["extension_px"] == 0
    assert row["lesion_fp_rate"] == 0.0
