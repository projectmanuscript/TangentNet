import os

import torch

from tangentnet.cgcp.propagation import _shift, _shift_grid_sample
from tangentnet.infer import infer_tiled, infer_whole
from tangentnet.losses import total_loss
from tangentnet.model import TangentNet


def test_shift_matches_grid_sample_and_direction():
    u = torch.rand(1, 3, 20, 24, dtype=torch.float64)
    dx = torch.tensor([1.5, -2.25, 0.0], dtype=torch.float64)
    dy = torch.tensor([0.0, 0.75, -3.5], dtype=torch.float64)
    assert torch.allclose(_shift(u, dx, dy), _shift_grid_sample(u, dx, dy), atol=1e-10)
    v = torch.zeros(1, 1, 5, 5)
    v[0, 0, 2, 3] = 1
    out = _shift(v, torch.tensor([1.0]), torch.tensor([0.0]))  # out(x) = u(x + d): content moves left
    assert out[0, 0, 2, 2] == 1


def test_completion_bridges_gap_not_tip():
    import sys

    sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(__file__)), "scripts"))
    from mechanism_tests import exact_o, pattern, support

    m, a, r, (py, px) = pattern("tip")
    assert support(m, exact_o("", m, a), r)[py, px] < 1e-3
    m, a, r, (py, px) = pattern("gap8")
    assert support(m, exact_o("", m, a), r)[py, px] > 0.5
    assert support(m, exact_o("", m, a), r, prop="iso")[py, px] < 0.2


def test_parameter_counts():
    m = TangentNet("multi", "lifted", backbone="unet18", pretrained=False)
    trunk = sum(p.numel() for p in m.head.trunk.parameters())
    heads = sum(p.numel() for n, p in m.head.named_parameters() if n.startswith(("o.", "r.")))
    assert 9200 <= trunk <= 9400 and heads == 429
    assert sum(p.numel() for p in m.cgcp.refiner.parameters()) == 3073


def test_all_variants_forward_and_loss():
    x = torch.randn(1, 3, 64, 64)
    K = 12
    batch = dict(
        vessel=(torch.rand(1, 1, 64, 64) > 0.8).float(),
        fov=torch.ones(1, 1, 64, 64),
        o_star=torch.rand(1, K, 64, 64),
        theta=torch.rand(1, 1, 64, 64) * 3,
        radius=torch.rand(1, 1, 64, 64) + 1,
        w_o=torch.ones(1, 1, 64, 64),
        w_r=torch.ones(1, 1, 64, 64),
        skel_tube=torch.zeros(1, 1, 64, 64),
    )
    for mode, prop, extra in (
        ("mask", "none", dict(lam_sk=1.0)),
        ("multi", "none", {}),
        ("multi", "iso", {}),
        ("single", "lifted", {}),
        ("multi", "lifted", dict(lam_sk=1.0, lam_cl=0.5)),
    ):
        m = TangentNet(mode, prop, backbone="unet18", pretrained=False, checkpoint=False)
        out = m(x)
        assert out["logit"].shape == (1, 1, 64, 64)
        assert len(out["zs"]) == (0 if prop == "none" else 2)
        L, parts = total_loss(out, batch, dict(mode=mode, **extra))
        assert torch.isfinite(L)
        L.backward()
    a6 = TangentNet("multi", "lifted", backbone="unet18", pretrained=False, two_sided=False)
    a7 = TangentNet("multi", "lifted", backbone="unet18", pretrained=False, radius_adaptive=False)
    assert not a6.cgcp.two_sided and not a7.cgcp.radius_adaptive


def test_refiner_starts_as_identity():
    m = TangentNet("multi", "lifted", backbone="unet18", pretrained=False).eval()
    with torch.no_grad():
        out = m(torch.randn(1, 3, 64, 64))
    assert torch.allclose(out["zs"][-1], out["z0"])


def test_whole_and_tiled_inference_shapes():
    m = TangentNet("multi", "lifted", backbone="unet18", pretrained=False).eval()
    x = torch.randn(1, 3, 600, 700)
    pw, ow, rw = infer_whole(m, x, amp=False)
    pt, ot, rt = infer_tiled(m, x, amp=False)
    assert pw.shape == pt.shape == (1, 1, 600, 700) and ow.shape == ot.shape == (1, 12, 600, 700)
