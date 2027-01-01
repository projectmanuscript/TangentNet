"""Readers for the raw datasets. Files are found by name anywhere under each dataset folder.

FIVES      <split>/Original/<n>_<A|D|G|N>.png, <split>/Ground truth/<n>_<A|D|G|N>.png
STARE      im0001.ppm[.gz]; labels-ah/im0001.ah.ppm[.gz], labels-vk/im0001.vk.ppm[.gz]
DRIVE      21_training.tif, 21_manual1.gif, 21_training_mask.gif; 01_test.tif, 01_manual1.gif, 01_manual2.gif
CHASE_DB1  Image_01L.jpg, Image_01L_1stHO.png, Image_01L_2ndHO.png
HRF        01_h.jpg, manual1/01_h.tif, mask/01_h_mask.tif
IDRiD      IDRiD_01.jpg; IDRiD_01_MA.tif, _HE.tif, _EX.tif, _SE.tif
RITE       01_test.tif with AV/01_test.png
"""

from __future__ import annotations

import gzip
import os
import re

import cv2
import numpy as np

FIVES_CLASS = {"A": "AMD", "D": "DR", "G": "glaucoma", "N": "normal"}


def walk(root):
    out = []
    for d, _, fs in os.walk(root):
        for f in fs:
            out.append(os.path.join(d, f))
    return sorted(out)


def read_image(path, gray=False):
    """Reads png/jpg/tif/ppm(.gz)/gif."""
    if path is None:
        return None
    if path.endswith(".gz"):
        data = gzip.decompress(open(path, "rb").read())
        im = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_UNCHANGED)
    elif path.lower().endswith(".gif"):
        from PIL import Image

        im = np.array(Image.open(path).convert("RGB"))[..., ::-1]
    else:
        im = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if im is None:
        raise IOError(f"cannot read {path}")
    if im.dtype != np.uint8:
        im = (im.astype(np.float32) / max(float(im.max()), 1) * 255).astype(np.uint8)
    if gray:
        return im if im.ndim == 2 else cv2.cvtColor(im[..., :3], cv2.COLOR_BGR2GRAY)
    if im.ndim == 2:
        im = cv2.cvtColor(im, cv2.COLOR_GRAY2BGR)
    return cv2.cvtColor(im[..., :3], cv2.COLOR_BGR2RGB)


def read_mask(path):
    """Binary mask."""
    if path is None:
        return None
    if path.lower().endswith((".tif", ".tiff", ".png")):
        from PIL import Image

        with Image.open(path) as im:
            if im.mode == "P":
                return (np.array(im.convert("RGB")).max(-1) > 127).astype(np.uint8)
    return (read_image(path).max(-1) > 127).astype(np.uint8)


def _find(files, pattern):
    rx = re.compile(pattern, re.I)
    return [f for f in files if rx.search(os.path.basename(f))]


def _item(**kw):
    base = dict(gt=None, gt2=None, fov=None, cls=None, split=None, lesions={}, av=None)
    base.update(kw)
    return base


def read_fives(root):
    files = walk(root)
    items = []
    for f in _find(files, r"^\d+_[ADGN]\.png$"):
        parts = f.replace("\\", "/").lower().split("/")
        if "original" not in parts[-2]:
            continue
        name = os.path.basename(f)
        split = "test" if "/test/" in f.replace("\\", "/").lower() else "train"
        gt = [
            g
            for g in files
            if os.path.basename(g) == name
            and "ground" in g.lower()
            and (("/test/" in g.replace("\\", "/").lower()) == (split == "test"))
        ]
        n, c = name[:-4].split("_")
        items.append(
            _item(
                id=f"{split}_{n}_{c}",
                image=f,
                gt=gt[0] if gt else None,
                cls=FIVES_CLASS[c.upper()],
                split=split,
            )
        )
    return sorted(items, key=lambda d: d["id"])


def read_stare(root):
    files = walk(root)
    ah = {os.path.basename(f).split(".")[0]: f for f in _find(files, r"^im\d{4}\.ah\.ppm(\.gz)?$")}
    vk = {os.path.basename(f).split(".")[0]: f for f in _find(files, r"^im\d{4}\.vk\.ppm(\.gz)?$")}
    imgs = {os.path.basename(f).split(".")[0]: f for f in _find(files, r"^im\d{4}\.ppm(\.gz)?$")}
    return [
        _item(id=k, image=imgs[k], gt=ah[k], gt2=vk.get(k), split="test") for k in sorted(ah) if k in imgs
    ]


def read_drive(root):
    files = walk(root)
    items = []
    for f in _find(files, r"^\d{2}_(training|test)\.tif$"):
        n, split = os.path.basename(f)[:-4].split("_")
        g1 = _find(files, rf"^{n}_manual1\.gif$")
        g2 = _find(files, rf"^{n}_manual2\.gif$")
        fov = _find(files, rf"^{n}_{split}_mask\.gif$")
        items.append(
            _item(
                id=f"{split}_{n}",
                image=f,
                gt=g1[0] if g1 else None,
                gt2=g2[0] if g2 else None,
                fov=fov[0] if fov else None,
                split="train" if split == "training" else "test",
            )
        )
    return items


def read_chase(root):
    files = walk(root)
    items = []
    for f in _find(files, r"^Image_\d{2}[LR]\.jpg$"):
        n = os.path.basename(f)[:-4]
        g1, g2 = _find(files, rf"^{n}_1stHO\.png$"), _find(files, rf"^{n}_2ndHO\.png$")
        items.append(_item(id=n, image=f, gt=g1[0] if g1 else None, gt2=g2[0] if g2 else None, split="test"))
    return items


def read_hrf(root):
    files = walk(root)
    items = []
    for f in _find(files, r"^\d{2}_(h|dr|g)\.(jpg|JPG|jpeg)$"):
        if "manual" in f.lower() or "mask" in os.path.basename(f).lower():
            continue
        n = os.path.splitext(os.path.basename(f))[0]
        gt = [g for g in _find(files, rf"^{n}\.tif$") if "manual" in g.lower()]
        fov = _find(files, rf"^{n}_mask\.tif$")
        cls = {"h": "healthy", "dr": "DR", "g": "glaucoma"}[n.split("_")[1].lower()]
        items.append(
            _item(id=n, image=f, gt=gt[0] if gt else None, fov=fov[0] if fov else None, cls=cls, split="test")
        )
    return items


def read_idrid(root):
    files = walk(root)
    items = []
    for f in _find(files, r"^IDRiD_\d{2}\.jpg$"):
        n = os.path.basename(f)[:-4]
        les = {}
        for k in ("MA", "HE", "EX", "SE"):
            m = _find(files, rf"^{n}_{k}\.tif$")
            les[k] = m[0] if m else None
        split = "test" if "test" in f.lower() else "train"
        items.append(_item(id=f"{split}_{n}", image=f, lesions=les, split=split))
    return items


def read_rite(root):
    files = walk(root)
    items = []
    for f in _find(files, r"^\d{2}_(training|test)\.(tif|png)$"):
        p = f.replace("\\", "/").lower()
        if "/images/" not in p:
            continue
        n = os.path.splitext(os.path.basename(f))[0]
        av = [g for g in _find(files, rf"^{n}\.png$") if "/av/" in g.replace("\\", "/").lower()]
        vs = [g for g in _find(files, rf"^{n}\.png$") if "/vessel" in g.replace("\\", "/").lower()]
        items.append(
            _item(
                id=n,
                image=f,
                av=av[0] if av else None,
                gt=vs[0] if vs else None,
                split="test" if "test" in n else "train",
            )
        )
    return items


READERS = dict(
    fives=read_fives,
    stare=read_stare,
    drive=read_drive,
    chase_db1=read_chase,
    hrf=read_hrf,
    idrid=read_idrid,
    rite=read_rite,
)
EXPECTED = dict(fives=800, stare=20, drive=40, chase_db1=28, hrf=45, idrid=81, rite=40)


def rite_av(av_rgb):
    r, g, b = (av_rgb[..., i] > 127 for i in range(3))
    white = r & g & b
    artery = (r & ~b & ~white) | (g & ~r & ~b)
    vein = (b & ~r & ~white) | (g & ~r & ~b)
    return artery.astype(np.uint8), vein.astype(np.uint8), white.astype(np.uint8)
