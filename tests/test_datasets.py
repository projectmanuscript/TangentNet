"""Readers find files by name in the layouts the datasets ship with, and make_targets caches them."""

import gzip
import os

import cv2
import numpy as np
from PIL import Image

import make_targets
from tangentnet.datasets import READERS


def _fundus(h, w, seed=0):
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w]
    fov = np.hypot(yy - h / 2, xx - w / 2) < 0.45 * min(h, w)
    img = np.zeros((h, w, 3), np.uint8)
    img[fov] = (180, 90, 40)
    gt = np.zeros((h, w), np.uint8)
    gt[h // 2 - 2 : h // 2 + 2, w // 4 : 3 * w // 4] = 255
    gt[h // 4 : 3 * h // 4, w // 2 - 2 : w // 2 + 2] = 255
    img[gt > 0] = (120, 50, 20)
    return img + rng.integers(0, 5, img.shape).astype(np.uint8), gt, fov.astype(np.uint8) * 255


def _w(path, arr):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    if path.endswith(".gif"):
        Image.fromarray(arr).save(path)
    elif path.endswith(".gz"):
        ok, buf = cv2.imencode(".ppm", np.repeat(arr[..., None], 3, 2) if arr.ndim == 2 else arr[..., ::-1])
        open(path, "wb").write(gzip.compress(buf.tobytes()))
    else:
        cv2.imwrite(path, arr if arr.ndim == 2 else arr[..., ::-1])


def test_readers_and_cache(tmp_path):
    r = tmp_path
    img, gt, fov = _fundus(200, 220)
    _w(f"{r}/FIVES/train/Original/1_A.png", img)
    _w(f"{r}/FIVES/train/Ground truth/1_A.png", gt)
    _w(f"{r}/FIVES/test/Original/2_N.png", img)
    _w(f"{r}/FIVES/test/Ground truth/2_N.png", gt)
    _w(f"{r}/STARE/stare-images/im0001.ppm.gz", img)
    _w(f"{r}/STARE/labels-ah/im0001.ah.ppm.gz", gt)
    _w(f"{r}/STARE/labels-vk/im0001.vk.ppm.gz", gt)
    _w(f"{r}/CHASE/Image_01L.jpg", img)
    _w(f"{r}/CHASE/Image_01L_1stHO.png", gt)
    _w(f"{r}/CHASE/Image_01L_2ndHO.png", gt)
    _w(f"{r}/HRF/images/01_dr.JPG", img)
    _w(f"{r}/HRF/manual1/01_dr.tif", gt)
    _w(f"{r}/HRF/mask/01_dr_mask.tif", fov)
    _w(f"{r}/DRIVE/test/images/01_test.tif", img)
    _w(f"{r}/DRIVE/test/1st_manual/01_manual1.gif", gt)
    _w(f"{r}/DRIVE/test/2nd_manual/01_manual2.gif", gt)
    _w(f"{r}/DRIVE/test/mask/01_test_mask.gif", fov)
    seg = f"{r}/IDRiD/A. Segmentation"
    _w(f"{seg}/1. Original Images/a. Training Set/IDRiD_01.jpg", img)
    _w(f"{seg}/2. All Segmentation Groundtruths/a. Training Set/2. Haemorrhages/IDRiD_01_HE.tif", gt)
    expect = dict(
        fives=("FIVES", 2),
        stare=("STARE", 1),
        chase_db1=("CHASE", 1),
        hrf=("HRF", 1),
        drive=("DRIVE", 1),
        idrid=("IDRiD", 1),
    )
    for name, (folder, n) in expect.items():
        items = READERS[name](f"{r}/{folder}")
        assert len(items) == n, (name, items)
        if name != "idrid":
            assert all(it["gt"] for it in items), name
    it = READERS["fives"](f"{r}/FIVES")
    assert {i["cls"] for i in it} == {"AMD", "normal"} and {i["split"] for i in it} == {"train", "test"}
    assert READERS["stare"](f"{r}/STARE")[0]["gt2"] and READERS["hrf"](f"{r}/HRF")[0]["cls"] == "DR"
    assert READERS["idrid"](f"{r}/IDRiD")[0]["lesions"]["HE"]
    meta = make_targets.process(("drive", READERS["drive"](f"{r}/DRIVE")[0], str(tmp_path / "out")))
    assert meta["has_gt"] and meta["has_obs2"]
    from tangentnet.data import load_record
    from tangentnet.preprocess.core import fov_diameter

    assert (
        abs(fov_diameter(load_record(str(tmp_path / "out"), meta["id"])["fov"]) - 960) <= 3
    )  # FOV normalised to 960 px


def test_read_mask_palette_lesion(tmp_path):
    """IDRiD lesion masks are palette .tif files with the lesion in pure red (gray value 76)."""
    from tangentnet.datasets import read_mask

    m = np.zeros((20, 30), np.uint8)
    m[5:9, 10:15] = 1
    im = Image.fromarray(m, mode="P")
    im.putpalette([0, 0, 0, 255, 0, 0] + [0] * 762)
    p = str(tmp_path / "IDRiD_01_HE.tif")
    im.save(p)
    assert np.array_equal(read_mask(p), m)
    rgba = np.zeros((20, 30, 4), np.uint8)
    rgba[..., 3] = 255
    rgba[5:9, 10:15, 0] = 255
    p2 = str(tmp_path / "IDRiD_02_HE.tif")
    Image.fromarray(rgba, mode="RGBA").save(p2)
    assert np.array_equal(read_mask(p2), m)
