"""Resume test."""

import json
import os

import train


def _losses(out):
    return {
        r["it"]: r["total"] for r in map(json.loads, open(os.path.join(out, "log.jsonl"))) if "total" in r
    }


def test_stop_and_resume_continues_loss_curve(tiny_cache, tmp_path):
    common = [
        "--cache",
        tiny_cache,
        "--mode",
        "multi",
        "--prop",
        "lifted",
        "--backbone",
        "unet18",
        "--pretrained",
        "0",
        "--iters",
        "50",
        "--batch",
        "2",
        "--patch",
        "64",
        "--val_every",
        "25",
        "--warmup",
        "5",
        "--workers",
        "0",
        "--log_every",
        "5",
        "--amp",
        "0",
        "--device",
        "cpu",
    ]
    a, b = str(tmp_path / "a"), str(tmp_path / "b")
    train.main(common + ["--out", a])
    train.main(common + ["--out", b, "--stop_at", "30"])
    assert not os.path.exists(os.path.join(b, "done.json"))
    train.main(common + ["--out", b, "--resume"])
    la, lb = _losses(a), _losses(b)
    for it in (35, 40, 45, 50):
        assert abs(la[it] - lb[it]) < 1e-5, (it, la[it], lb[it])
    for f in ("best.pt", "latest.pt", "threshold.json", "val_summary.json", "done.json"):
        assert os.path.exists(os.path.join(b, f))
