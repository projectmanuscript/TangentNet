import numpy as np

from tangentnet.eval.failure import error_types, haemorrhage_patterns
from tangentnet.stats import bootstrap_diff, holm


def _tree():
    H = W = 200
    gt = np.zeros((H, W), bool)
    gt[98:103, 20:180] = True  # trunk, radius ~2.5
    for k in range(70):  # thick branch up from x = 100
        gt[98 - k, 99:104] = True
    gt[140:142, 40:160] = True
    yy, xx = np.mgrid[0:H, 0:W]
    fov = np.hypot(yy - 100, xx - 100) <= 99
    return gt & fov, fov


def test_error_types_land_in_the_right_class():
    gt, fov = _tree()
    pred = gt.copy()
    yy, xx = np.mgrid[0:200, 0:200]
    rim = (np.hypot(yy - 100, xx - 100) > 92) & (np.abs(yy - 100) < 6) & (xx < 60) & fov
    pred |= rim  # FP at the rim (outside the trunk)
    pred[103:140, 150:153] = True
    pred[28:40, 99:104] = False
    pred[141:142, 60:80] = False  # FN on the thin vessel (radius < 1.5)
    pred[96:98, 120:140] = True
    res = error_types(pred, gt, fov)
    classes = {e["cls"] for e in res}
    assert {"rim", "parallel_bridge", "trimmed_end", "thin_miss", "boundary"} <= classes, res


def test_haemorrhage_patterns():
    K = 12
    yy, xx = np.mgrid[0:64, 0:64]
    m = np.hypot(yy - 32, xx - 32) <= 10
    psi = np.mod(np.arctan2(yy - 32, xx - 32), np.pi)
    th = np.arange(K) * np.pi / K
    for kind, ang, want in (("ring", psi + np.pi / 2, "ring"), ("radial", psi, "radial")):
        o = np.exp(5 * (np.cos(2 * (th[:, None, None] - np.mod(ang, np.pi)[None])) - 1)).astype(np.float32)
        assert haemorrhage_patterns(o, m)[0]["pattern"] == want
    assert haemorrhage_patterns(np.full((K, 64, 64), 0.1, np.float32), m)[0]["pattern"] == "diffuse"


def test_holm():
    sig, adj = holm([0.01, 0.04, 0.03, 0.005])
    assert list(sig) == [True, False, False, True]
    assert np.allclose(adj, [0.03, 0.06, 0.06, 0.02])


def test_bootstrap():
    rng = np.random.default_rng(1)
    A = rng.normal(0.8, 0.05, (200, 3))
    B = A - 0.02 + rng.normal(0, 0.005, (200, 3))
    r = bootstrap_diff(A, B, n_boot=2000)
    assert r["lo"] > 0 and r["p"] < 0.01 and abs(r["diff"] - 0.02) < 0.005
    r0 = bootstrap_diff(A, A, n_boot=500)
    assert r0["diff"] == 0 and r0["p"] == 1.0
