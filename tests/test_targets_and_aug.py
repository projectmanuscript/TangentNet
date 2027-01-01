import math

import numpy as np

from tangentnet.data import affine_for_patch, warp_record
from tangentnet.targets.v2 import angle_diff, compute_targets_v2, kappa_target, render_bins


def _line_mask(H=128, W=128, ang=30.0, r=3):
    yy, xx = np.mgrid[0:H, 0:W]
    t = math.radians(ang)
    d = np.abs(-(xx - W / 2) * math.sin(t) + (yy - H / 2) * math.cos(t))
    return (d <= r).astype(np.uint8)


def test_kappa_neighbour_bin_half():
    K = 12
    o = render_bins(np.array([[0.0, np.nan, np.nan]]), K, kappa_target(K))
    assert abs(o[1, 0] - 0.5) < 1e-6 and abs(o[0, 0] - 1) < 1e-6


def test_line_target_angle():
    m = _line_mask(ang=30)
    fov = np.ones_like(m)
    t = compute_targets_v2(m, fov)
    a = t["angles"][..., 0][(t["skeleton"] > 0)]
    a = a[~np.isnan(a)]
    assert np.degrees(np.median(angle_diff(a, math.radians(30)))) < 2


def test_crossing_gets_two_axes():
    m = np.maximum(_line_mask(ang=0, r=2), _line_mask(ang=70, r=2))
    t = compute_targets_v2(m, np.ones_like(m))
    c = t["angles"][64, 64]
    assert np.sum(~np.isnan(c)) == 2
    got = sorted(np.degrees(c[~np.isnan(c)]))
    assert min(abs(got[0] - 0), abs(got[0] - 180)) < 8 and abs(got[1] - 70) < 8


def test_rotation_keeps_targets_exact():
    """Warped orientation target agrees with the orientation measured on the warped mask."""
    m = _line_mask(256, 256, ang=20, r=3)
    fov = np.ones_like(m)
    t = compute_targets_v2(m, fov)
    rec = dict(
        img=np.zeros((256, 256, 3), np.float32),
        fov=fov,
        vessel=t["vessel"],
        angles=t["angles"],
        radius=t["radius"],
        w_o=t["w_o"],
        w_r=t["w_r"],
    )
    for a_deg, hf, vf, s in ((35.0, False, False, 1.0), (120.0, True, False, 1.1), (250.0, False, True, 0.9)):
        M = affine_for_patch(128, 128, a_deg, s, 128)
        p = warp_record(rec, M, 128, hf, vf, a_deg, s)
        t2 = compute_targets_v2((p["vessel"] > 0.5).astype(np.uint8), np.ones((128, 128), np.uint8))
        sk = (t2["skeleton"] > 0) & ~np.isnan(p["angles"][..., 0])
        d = np.degrees(angle_diff(p["angles"][..., 0][sk], t2["angles"][..., 0][sk]))
        assert np.median(d) < 3, (a_deg, hf, vf, np.median(d))
        r_in = p["radius"][sk]
        assert abs(np.median(r_in) - 3 * s) < 0.8
