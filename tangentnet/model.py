"""TangentNet network."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from tangentnet.cgcp.propagation import CGCP
from tangentnet.targets.v2 import kappa_target

FEAT = 32


def make_backbone(name: str = "unet34", pretrained: bool = True) -> nn.Module:
    """U-Net, ResNet-34 encoder, 32-channel output at full resolution."""
    if name == "frunet":
        from tangentnet.frunet import FR_UNet

        return FR_UNet(num_classes=FEAT, num_channels=3)
    import segmentation_models_pytorch as smp

    enc = {"unet34": "resnet34", "unet18": "resnet18"}[name]
    return smp.Unet(
        encoder_name=enc,
        encoder_weights="imagenet" if pretrained else None,
        decoder_channels=(256, 128, 64, 32, 32),
        classes=FEAT,
        activation=None,
    )


class FieldHead(nn.Module):
    """3x3 conv (32->32) + BN + GELU shared trunk, then 1x1 heads p (1), o (K or 2), r (1)."""

    def __init__(self, mode: str = "multi", K: int = 12):
        super().__init__()
        self.mode = mode
        self.trunk = nn.Sequential(nn.Conv2d(FEAT, FEAT, 3, padding=1), nn.BatchNorm2d(FEAT), nn.GELU())
        self.p = nn.Conv2d(FEAT, 1, 1)
        if mode == "multi":
            self.o = nn.Conv2d(FEAT, K, 1)
        elif mode == "single":
            self.o = nn.Conv2d(FEAT, 2, 1)
        if mode in ("multi", "single"):
            self.r = nn.Conv2d(FEAT, 1, 1)

    def forward(self, f):
        h = self.trunk(f)
        z = self.p(h)
        if self.mode == "mask":
            return z, None, None
        return z, self.o(h), 0.5 + F.softplus(self.r(h))


def single_to_bins(v: torch.Tensor, K: int) -> torch.Tensor:
    with torch.autocast(device_type=v.device.type, enabled=False):
        v = v.float()
        n = torch.sqrt((v**2).sum(1, keepdim=True) + 1e-6)
        mag = n.clamp(max=1.0)
        th = torch.arange(K, device=v.device, dtype=v.dtype).view(1, K, 1, 1) * math.pi / K
        cos_d = (torch.cos(2 * th) * v[:, 0:1] + torch.sin(2 * th) * v[:, 1:2]) / n
        return mag * torch.exp(kappa_target(K) * (cos_d - 1))


class TangentNet(nn.Module):
    def __init__(
        self,
        mode: str = "multi",
        prop: str = "lifted",
        K: int = 12,
        backbone: str = "unet34",
        pretrained: bool = True,
        iters_prop: int = 2,
        kappa: float = 4.0,
        l_min: float = 12.0,
        two_sided: bool = True,
        radius_adaptive: bool = True,
        fixed_reach: float = 16.0,
        checkpoint: bool = True,
    ):
        super().__init__()
        assert mode in ("mask", "single", "multi") and prop in ("none", "lifted", "iso")
        if prop != "none" and mode == "mask":
            raise ValueError("propagation needs the orientation/radius heads (--mode single|multi)")
        if prop == "lifted" and mode not in ("single", "multi"):
            raise ValueError("lifted propagation needs orientations")
        self.mode, self.prop, self.K = mode, prop, K
        self.backbone = make_backbone(backbone, pretrained)
        self.head = FieldHead(mode, K)
        self.cgcp = None
        if prop != "none":
            self.cgcp = CGCP(
                K=K,
                prop=prop,
                kappa_reach=kappa,
                l_min=l_min,
                iters=iters_prop,
                two_sided=two_sided,
                radius_adaptive=radius_adaptive,
                fixed_reach=fixed_reach,
                checkpoint=checkpoint,
            )

    def forward(self, x):
        f = self.backbone(x)
        z0, o_logit, r = self.head(f)
        o = None
        if self.mode == "multi":
            o = torch.sigmoid(o_logit)
        elif self.mode == "single":
            o = single_to_bins(o_logit, self.K)
        zs = []
        if self.cgcp is not None:
            zs, _ = self.cgcp(z0, o if self.prop == "lifted" else None, r)
        return dict(z0=z0, zs=zs, logit=zs[-1] if zs else z0, o_logit=o_logit, o=o, r=r)


def build_model(cfg: dict) -> TangentNet:
    return TangentNet(
        mode=cfg["mode"],
        prop=cfg["prop"],
        K=cfg.get("K", 12),
        backbone=cfg.get("backbone", "unet34"),
        pretrained=cfg.get("pretrained", True),
        iters_prop=cfg.get("iters_prop", 2),
        kappa=cfg.get("kappa", 4.0),
        l_min=cfg.get("l_min", 12.0),
        two_sided=bool(cfg.get("two_sided", 1)),
        radius_adaptive=bool(cfg.get("radius_adaptive", 1)),
        fixed_reach=cfg.get("fixed_reach", 16.0),
    )


def count_parameters(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters())
