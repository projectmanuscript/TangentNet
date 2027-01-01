"""Train one model."""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from tangentnet.data import (
    PatchDataset,
    SampleRange,
    load_index,
    load_record,
    prepare_input,
    to_tensor_input,
)
from tangentnet.eval.vessel_analysis import topology_fov
from tangentnet.infer import predict
from tangentnet.losses import total_loss
from tangentnet.metrics import cldice, conventional, pooled_f1_threshold
from tangentnet.model import build_model, count_parameters


def parse(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cache", required=True)
    ap.add_argument(
        "--split", default=None, help="split json (train/val/test ids); default: the index's split field"
    )
    ap.add_argument("--out", required=True)
    ap.add_argument("--mode", default="multi", choices=["mask", "single", "multi"])
    ap.add_argument("--prop", default="lifted", choices=["none", "lifted", "iso"])
    ap.add_argument("--two_sided", type=int, default=1)
    ap.add_argument("--radius_adaptive", type=int, default=1)
    ap.add_argument("--K", type=int, default=12)
    ap.add_argument("--iters_prop", type=int, default=2)
    ap.add_argument("--kappa", type=float, default=4.0)
    ap.add_argument("--l_min", type=float, default=12.0)
    ap.add_argument("--lam_o", type=float, default=0.5)
    ap.add_argument("--lam_r", type=float, default=0.5)
    ap.add_argument("--pos_w", type=float, default=1.0, help="orientation BCE positive weight (plan: 1)")
    ap.add_argument("--lam_sk", type=float, default=0.0)
    ap.add_argument("--lam_cl", type=float, default=0.0)
    ap.add_argument("--backbone", default="unet34", choices=["unet34", "unet18", "frunet"])
    ap.add_argument("--pretrained", type=int, default=1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--iters", type=int, default=20000)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument(
        "--accum",
        type=int,
        default=1,
        help="split each batch into this many micro-batches (gradient accumulation) to fit a small GPU; "
        "same patches and effective batch, only BatchNorm sees smaller batches",
    )
    ap.add_argument("--patch", type=int, default=384)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--warmup", type=int, default=1000)
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--val_every", type=int, default=2000)
    ap.add_argument("--infer", default="whole", choices=["whole", "tiled"])
    ap.add_argument("--val_both_modes", action="store_true")
    ap.add_argument("--amp", type=int, default=1)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument(
        "--stop_at", type=int, default=0, help="stop (as if interrupted) after this iteration; testing"
    )
    ap.add_argument("--log_every", type=int, default=50)
    ap.add_argument(
        "--max_val", type=int, default=0, help="use only the first N validation images (debugging)"
    )
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return ap.parse_args(argv)


def lr_lambda(warmup, total):
    def f(it):
        if it < warmup:
            return (it + 1) / warmup
        return 0.5 * (1 + math.cos(math.pi * min(1.0, (it - warmup) / max(1, total - warmup))))

    return f


def rng_state():
    st = dict(python=random.getstate(), numpy=np.random.get_state(), torch=torch.get_rng_state())
    if torch.cuda.is_available():
        st["cuda"] = torch.cuda.get_rng_state_all()
    return st


def set_rng_state(st):
    random.setstate(st["python"])
    np.random.set_state(st["numpy"])
    torch.set_rng_state(st["torch"])
    if "cuda" in st and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(st["cuda"])


def get_splits(a, index):
    if a.split:
        s = json.load(open(a.split))
        return s["train"], s["val"]
    return [r["id"] for r in index if r["split"] == "train"], [r["id"] for r in index if r["split"] == "val"]


def load_val(cache, ids):
    out = []
    for rid in ids:
        d = load_record(cache, rid)
        fov = d["fov"] > 0
        out.append(
            dict(
                id=rid,
                x=to_tensor_input(prepare_input(d["rgb"])),
                gt=(d["gt"] > 0) & fov,
                fov=fov,
                region=topology_fov(fov),
            )
        )
    return out


@torch.no_grad()
def validate(model, val, mode, amp, thr=0.5, hist=False):
    model.eval()
    f1s, cls = [], []
    pos = np.zeros(100)
    neg = np.zeros(100)
    for v in val:
        p, _, _ = predict(model, v["x"], mode, amp)
        pred = (p >= thr) & v["fov"]
        f1s.append(conventional(pred, None, v["gt"], v["fov"])["F1"])
        cls.append(cldice(pred, v["gt"], v["region"]))
        if hist:
            pv = p[v["fov"]]
            g = v["gt"][v["fov"]]
            pos += np.histogram(pv[g], 100, (0, 1))[0]
            neg += np.histogram(pv[~g], 100, (0, 1))[0]
    model.train()
    r = dict(F1=float(np.mean(f1s)), clDice=float(np.mean(cls)))
    r["score"] = 0.5 * r["F1"] + 0.5 * r["clDice"]
    if hist:
        r["pos_hist"], r["neg_hist"] = pos, neg
    return r


def log(out, rec):
    with open(os.path.join(out, "log.jsonl"), "a") as f:
        f.write(json.dumps(rec) + "\n")


def main(argv=None):
    a = parse(argv)
    os.makedirs(a.out, exist_ok=True)
    cfg = vars(a).copy()
    cfg_path = os.path.join(a.out, "config.json")
    if a.resume and os.path.exists(cfg_path):
        old = json.load(open(cfg_path))
        for k in (
            "mode",
            "prop",
            "two_sided",
            "radius_adaptive",
            "K",
            "iters_prop",
            "kappa",
            "l_min",
            "lam_o",
            "lam_r",
            "pos_w",
            "lam_sk",
            "lam_cl",
            "backbone",
            "seed",
            "iters",
            "batch",
            "patch",
            "lr",
            "wd",
            "warmup",
        ):
            if old.get(k) != cfg.get(k):
                print(f"resume: using saved {k}={old.get(k)} (command line had {cfg.get(k)})")
                cfg[k] = old.get(k)
        a = argparse.Namespace(
            **{
                **vars(a),
                **{
                    k: cfg[k]
                    for k in old
                    if k in cfg and k not in ("resume", "stop_at", "out", "device", "workers")
                },
            }
        )
    json.dump(cfg, open(cfg_path, "w"), indent=1)

    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    random.seed(a.seed)
    dev = torch.device(a.device)
    amp = bool(a.amp) and dev.type == "cuda"
    index = load_index(a.cache)
    train_ids, val_ids = get_splits(a, index)
    if a.max_val:
        val_ids = val_ids[: a.max_val]
    model = build_model(cfg).to(dev)
    print(
        f"model {a.mode}/{a.prop}: {count_parameters(model):,} parameters; {len(train_ids)} train, {len(val_ids)} val"
    )
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda(a.warmup, a.iters))
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    start, best = 0, dict(score=-1.0, it=-1)
    latest = os.path.join(a.out, "latest.pt")
    if a.resume and os.path.exists(latest):
        ck = torch.load(latest, map_location=dev, weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        scaler.load_state_dict(ck["scaler"])
        set_rng_state(ck["rng"])
        start, best = ck["it"], ck["best"]
        print(f"resumed at iteration {start}")
    if os.path.exists(os.path.join(a.out, "done.json")) and start >= a.iters:
        print("run already finished")
        return

    val = load_val(a.cache, val_ids)
    ds = PatchDataset(a.cache, train_ids, a.patch, a.K, a.seed)
    loader = torch.utils.data.DataLoader(
        ds,
        batch_size=a.batch // a.accum,
        sampler=SampleRange(start * a.batch, a.iters * a.batch),
        num_workers=a.workers,
        pin_memory=dev.type == "cuda",
        persistent_workers=a.workers > 0,
    )
    model.train()
    t0, it = time.time(), start
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    assert a.batch % a.accum == 0, "--batch must be divisible by --accum"
    micro = 0
    opt.zero_grad(set_to_none=True)
    for batch in loader:
        batch = {k: v.to(dev, non_blocking=True) for k, v in batch.items()}
        with torch.autocast(device_type=dev.type, enabled=amp):
            out = model(batch["image"])
            loss, parts = total_loss(out, batch, cfg)
        if not torch.isfinite(loss):
            log(a.out, dict(it=it, error="non-finite loss", parts=parts))
            json.dump(
                dict(status="failed", reason="non-finite loss", it=it),
                open(os.path.join(a.out, "failed.json"), "w"),
            )
            sys.exit(f"non-finite loss at iteration {it}")
        scaler.scale(loss / a.accum).backward()
        micro += 1
        if micro < a.accum:
            continue
        micro = 0
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), a.clip)
        scaler.step(opt)
        scaler.update()
        if amp and scaler.get_scale() < 1e-4:
            log(a.out, dict(it=it, error="AMP loss scale collapsed", scale=scaler.get_scale()))
            json.dump(
                dict(status="failed", reason="AMP loss scale collapsed (non-finite gradients)", it=it),
                open(os.path.join(a.out, "failed.json"), "w"),
            )
            sys.exit(f"AMP loss scale collapsed at iteration {it}: gradients are non-finite")
        opt.zero_grad(set_to_none=True)
        sched.step()
        it += 1
        if it % a.log_every == 0 or it == 1:
            rec = dict(
                it=it, lr=sched.get_last_lr()[0], sec_per_it=(time.time() - t0) / max(1, it - start), **parts
            )
            if dev.type == "cuda":
                rec["peak_mem_gb"] = torch.cuda.max_memory_allocated() / 1e9
            log(a.out, rec)
        if it % a.val_every == 0 or it == a.iters:
            r = validate(model, val, a.infer, amp)
            rec = dict(it=it, val_F1=r["F1"], val_clDice=r["clDice"], val_score=r["score"], infer=a.infer)
            if a.val_both_modes:
                other = "tiled" if a.infer == "whole" else "whole"
                r2 = validate(model, val, other, amp)
                rec.update({f"val_F1_{other}": r2["F1"], f"val_clDice_{other}": r2["clDice"]})
            log(a.out, rec)
            print(json.dumps(rec))
            if r["score"] > best["score"]:
                best = dict(score=r["score"], it=it, F1=r["F1"], clDice=r["clDice"])
                torch.save(dict(model=model.state_dict(), it=it, cfg=cfg), os.path.join(a.out, "best.pt"))
            torch.save(
                dict(
                    model=model.state_dict(),
                    opt=opt.state_dict(),
                    sched=sched.state_dict(),
                    scaler=scaler.state_dict(),
                    rng=rng_state(),
                    it=it,
                    best=best,
                    cfg=cfg,
                ),
                latest + ".tmp",
            )
            os.replace(latest + ".tmp", latest)
        if a.stop_at and it >= a.stop_at:
            torch.save(
                dict(
                    model=model.state_dict(),
                    opt=opt.state_dict(),
                    sched=sched.state_dict(),
                    scaler=scaler.state_dict(),
                    rng=rng_state(),
                    it=it,
                    best=best,
                    cfg=cfg,
                ),
                latest,
            )
            print(f"stopped at iteration {it} (--stop_at)")
            return
    secs = (time.time() - t0) / max(1, it - start)

    ck = torch.load(os.path.join(a.out, "best.pt"), map_location=dev, weights_only=False)
    model.load_state_dict(ck["model"])
    r = validate(model, val, a.infer, amp, hist=True)
    thr, f1 = pooled_f1_threshold(r["pos_hist"], r["neg_hist"])
    rt = validate(model, val, a.infer, amp, thr=thr)
    json.dump(
        dict(threshold=thr, pooled_F1=f1, infer=a.infer),
        open(os.path.join(a.out, "threshold.json"), "w"),
        indent=1,
    )
    summ = dict(
        best=best,
        threshold=thr,
        val_at_threshold=dict(F1=rt["F1"], clDice=rt["clDice"]),
        sec_per_it=secs,
        iters=a.iters,
        parameters=count_parameters(model),
    )
    if dev.type == "cuda":
        summ["peak_mem_gb"] = torch.cuda.max_memory_allocated() / 1e9
    json.dump(summ, open(os.path.join(a.out, "val_summary.json"), "w"), indent=1)
    json.dump(dict(status="done", it=it), open(os.path.join(a.out, "done.json"), "w"))
    print(json.dumps(summ))


if __name__ == "__main__":
    main()
