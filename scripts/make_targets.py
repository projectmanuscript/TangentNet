"""Cache a cohort at a 960 px field of view with v2 targets."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from multiprocessing import Pool

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from tangentnet.data import save_record
from tangentnet.datasets import EXPECTED, READERS, read_image, read_mask, rite_av
from tangentnet.preprocess.core import fov_from_red, normalise_scale
from tangentnet.targets.v2 import compute_targets_v2


def targets_fields(gt, fov):
    t = compute_targets_v2(gt * fov, fov)
    return dict(
        vessel=t["vessel"],
        angles=t["angles"].astype(np.float16),
        radius=t["radius"].astype(np.float16),
        w_o=t["w_o"].astype(np.float16),
        w_r=t["w_r"].astype(np.float16),
        junction_disc=t["junction_disc"].astype(np.uint8),
        skeleton=t["skeleton"],
        endpoints=np.asarray(t["endpoints"], np.int32).reshape(-1, 2),
        junctions=[
            dict(
                centroid=[float(v) for v in j["centroid"]],
                kind=j["kind"],
                degree=int(j["degree"]),
                radius=float(j["radius"]),
                axes=[float(a) for a in j["axes"]],
            )
            for j in t["junctions"]
        ],
    )


def rite_junctions(av, fov):
    """Junction GT from RITE A/V labels (pixels at the normalised scale)."""
    from skimage.morphology import skeletonize
    from tangentnet.targets.graph import build_graph
    from tangentnet.targets.v2 import angle_diff

    art, vein, unc = rite_av(av)
    out = []
    sa, sv = skeletonize(art > 0), skeletonize(vein > 0)
    from scipy import ndimage as ndi

    near = ndi.binary_dilation(sa, iterations=1) & ndi.binary_dilation(sv, iterations=1) & ~(unc > 0)
    lab, n = ndi.label(near, structure=np.ones((3, 3)))
    for c in ndi.center_of_mass(near, lab, range(1, n + 1)):
        out.append(dict(centroid=[float(c[0]), float(c[1])], kind="crossing", angle=None))
    for m in (art, vein):
        G = build_graph(m)
        for j in G.junctions:
            if j.degree == 3 and not unc[int(j.centroid[0]), int(j.centroid[1])]:
                out.append(dict(centroid=[float(v) for v in j.centroid], kind="bifurcation", angle=None))
    for j in out:
        if j["kind"] != "crossing":
            continue
        angs = []
        for s in (sa, sv):
            y, x = int(j["centroid"][0]), int(j["centroid"][1])
            pts = np.argwhere(s[max(0, y - 6) : y + 7, max(0, x - 6) : x + 7])
            if len(pts) >= 3:
                c = np.cov((pts - pts.mean(0)).T)
                w, v = np.linalg.eigh(c)
                angs.append(np.mod(np.arctan2(v[0, -1], v[1, -1]), np.pi))
        if len(angs) == 2:
            j["angle"] = float(np.degrees(angle_diff(angs[0], angs[1])))
    return [j for j in out if fov[int(j["centroid"][0]), int(j["centroid"][1])]]


def process(args):
    dataset, item, out = args
    rgb = read_image(item["image"])
    fov = read_mask(item["fov"]) if item.get("fov") else fov_from_red(rgb)
    masks = dict(gt=read_mask(item.get("gt")), gt2=read_mask(item.get("gt2")))
    for k, p in item.get("lesions", {}).items():
        masks[f"les_{k}"] = read_mask(p) if p else None
    av = read_image(item["av"]) if item.get("av") else None
    rgb2, fov2, m2, scale = normalise_scale(rgb, fov, masks, 960.0)
    rec = dict(rgb=rgb2, fov=fov2)
    for k, v in m2.items():
        if v is not None:
            rec[k] = v * fov2 if k.startswith("gt") else v
    if av is not None:
        import cv2

        h, w = rgb2.shape[:2]
        avs = cv2.resize(av, (w, h), interpolation=cv2.INTER_NEAREST)
        rec["av"] = avs
        if "gt" not in rec:
            a, v, u = rite_av(avs)
            rec["gt"] = ((a | v | u) > 0).astype(np.uint8) * fov2
        rec["junctions_gt_json"] = np.array(json.dumps(rite_junctions(avs, fov2)))
    if "gt" in rec:
        rec.update(targets_fields(rec["gt"], fov2))
    save_record(out, item["id"], rec)
    meta = dict(
        id=item["id"],
        cls=item.get("cls"),
        split=item.get("split"),
        scale=float(scale),
        shape=list(rgb2.shape[:2]),
        has_gt="gt" in rec,
        has_obs2="gt2" in rec,
        has_lesions=any(k.startswith("les_") for k in rec),
        has_av="av" in rec,
    )
    return meta


def process_synthetic(args):
    from tangentnet.synth import make_bench_image

    seed, split, out = args
    d = make_bench_image(seed)
    rid = f"{split}_{seed}"
    rec = dict(
        rgb=d["rgb"],
        fov=d["fov"],
        gt=d["gt"],
        les_HE=d["les_HE"],
        les_MA=d["les_MA"],
        les_EX=d["les_EX"],
        angles_exact=d["angles_exact"].astype(np.float16),
        radius_exact=d["radius_exact"].astype(np.float16),
        ends_exact=d["ends_exact"].astype(np.int32),
        junctions_gt_json=np.array(json.dumps(d["junctions_exact"])),
    )
    rec.update(targets_fields(d["gt"], d["fov"]))
    save_record(out, rid, rec)
    return dict(
        id=rid,
        cls="synthetic",
        split=split,
        scale=1.0,
        shape=list(d["gt"].shape),
        has_gt=True,
        has_obs2=False,
        has_lesions=True,
        has_av=False,
        seed=int(seed),
    )


def write_fives_split(index, path):
    if os.path.exists(path):
        print(f"{path} exists; left unchanged")
        return
    rng = np.random.default_rng(0)
    train = [r for r in index if r["split"] == "train"]
    test = sorted(r["id"] for r in index if r["split"] == "test")
    classes = sorted({r["cls"] for r in train})
    per = {c: sorted(r["id"] for r in train if r["cls"] == c) for c in classes}
    quota = {c: int(np.floor(90 * len(per[c]) / len(train))) for c in classes}
    for c in sorted(classes, key=lambda c: -(90 * len(per[c]) / len(train) - quota[c]))[
        : 90 - sum(quota.values())
    ]:
        quota[c] += 1
    val = []
    for c in classes:
        val += list(rng.choice(per[c], quota[c], replace=False))
    val = sorted(val)
    tr = sorted(set(r["id"] for r in train) - set(val))
    os.makedirs(os.path.dirname(path), exist_ok=True)
    json.dump(dict(train=tr, val=val, test=test), open(path, "w"), indent=1)
    print(f"wrote {path}: {len(tr)} train / {len(val)} val / {len(test)} test")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True, choices=sorted(READERS) + ["synthetic"])
    ap.add_argument("--root")
    ap.add_argument("--out")
    ap.add_argument(
        "--workers",
        type=int,
        default=int(os.environ.get("TANGENTNET_WORKERS", max(1, min(6, (os.cpu_count() or 2) - 1)))),
    )
    ap.add_argument("--dry_run", action="store_true")
    ap.add_argument("--allow_mismatch", action="store_true")
    ap.add_argument("--split_json", default=os.path.join(ROOT, "configs", "split_fives.json"))
    ap.add_argument("--n_train", type=int, default=200, help="synthetic: training images (seeds 0..)")
    ap.add_argument("--n_val", type=int, default=20, help="synthetic: validation images (seeds 5000..)")
    ap.add_argument("--n_test", type=int, default=50, help="synthetic: test images (seeds 9000..)")
    ap.add_argument("--limit", type=int, default=0, help="process only the first N items (debugging)")
    a = ap.parse_args()

    if a.dataset == "synthetic":
        jobs = (
            [(s, "train", a.out) for s in range(a.n_train)]
            + [(5000 + s, "val", a.out) for s in range(a.n_val)]
            + [(9000 + s, "test", a.out) for s in range(a.n_test)]
        )
        if a.dry_run:
            print(f"synthetic: {len(jobs)} images")
            return
        os.makedirs(a.out, exist_ok=True)
        with Pool(a.workers) as pool:
            index = list(pool.imap(process_synthetic, jobs))
        json.dump(index, open(os.path.join(a.out, "index.json"), "w"), indent=1)
        return

    items = READERS[a.dataset](a.root)
    n, exp = len(items), EXPECTED[a.dataset]
    print(f"{a.dataset}: found {n} images (expected {exp})")
    missing_gt = [
        it["id"]
        for it in items
        if a.dataset not in ("idrid",) and it.get("gt") is None and it.get("av") is None
    ]
    if missing_gt:
        print(f"  {len(missing_gt)} without a vessel label, e.g. {missing_gt[:3]}")
    if n != exp and not a.allow_mismatch:
        sys.exit(f"count mismatch for {a.dataset}: {n} != {exp}. Stop (use --allow_mismatch to override).")
    if a.dry_run:
        return
    if a.limit:
        items = items[: a.limit]
    os.makedirs(a.out, exist_ok=True)
    t = time.time()
    jobs = [(a.dataset, it, a.out) for it in items]
    if a.workers > 1:
        with Pool(a.workers) as pool:
            index = list(pool.imap(process, jobs, chunksize=1))
    else:
        index = [process(j) for j in jobs]
    json.dump(index, open(os.path.join(a.out, "index.json"), "w"), indent=1)
    print(f"cached {len(index)} images to {a.out} in {time.time() - t:.0f} s")
    if a.dataset == "fives":
        write_fives_split(index, a.split_json)


if __name__ == "__main__":
    main()
