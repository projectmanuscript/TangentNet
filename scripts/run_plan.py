"""Run the execution plan stage by stage."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PY = sys.executable
RAW = os.path.join(ROOT, "data", "raw")
CACHE = os.path.join(ROOT, "cache")
RUNS = os.path.join(ROOT, "runs")
SPLIT = os.path.join(ROOT, "configs", "split_fives.json")
DEC = os.path.join(ROOT, "configs", "decisions.json")

MODELS = {
    "b1": ["--mode", "mask", "--prop", "none"],
    "b3": ["--mode", "mask", "--prop", "none", "--lam_sk", "1.0"],
    "a2": ["--mode", "multi", "--prop", "none"],
    "a4": ["--mode", "single", "--prop", "lifted"],
    "a5": ["--mode", "multi", "--prop", "lifted"],
    "a6": ["--mode", "multi", "--prop", "lifted", "--two_sided", "0"],
    "a7": ["--mode", "multi", "--prop", "lifted", "--radius_adaptive", "0"],
    "a11": ["--mode", "multi", "--prop", "lifted", "--lam_sk", "1.0"],
    "a5fb": [
        "--mode",
        "multi",
        "--prop",
        "lifted",
        "--iters_prop",
        "1",
        "--l_min",
        "8",
    ],  # Gate 3 fallback A5'
    "b2": [
        "--mode",
        "mask",
        "--prop",
        "none",
        "--lam_cl",
        "0.5",
    ],
    "b7": ["--mode", "mask", "--prop", "none", "--backbone", "frunet", "--pretrained", "0"],
}
FALLBACK = ["--iters_prop", "1", "--l_min", "8"]


def model_flags(model):
    flags = list(MODELS[model])
    if model in ("a5", "a6") and decisions().get("gate3_fallback", {}).get("replace"):
        flags += FALLBACK
    return flags


DATASETS = [
    ("fives", "FIVES"),
    ("stare", "STARE"),
    ("chase_db1", "CHASE_DB1"),
    ("hrf", "HRF"),
    ("idrid", "IDRiD"),
    ("drive", "DRIVE"),
    ("rite", "RITE"),
]


def sh(args, check=True):
    print("+", " ".join(str(a) for a in args), flush=True)
    r = subprocess.run([str(a) for a in args], cwd=ROOT)
    if check and r.returncode:
        sys.exit(f"command failed ({r.returncode})")
    return r.returncode


def decisions():
    return json.load(open(DEC)) if os.path.exists(DEC) else {}


def done(run):
    return os.path.exists(os.path.join(RUNS, run, "done.json"))


ACCUM = int(os.environ.get("TN_ACCUM", "1"))
LOADER_WORKERS = int(os.environ.get("TN_LOADER_WORKERS", "4"))


def train_cmd(model, seed, extra=()):
    d = decisions()
    iters = d.get("short_training", {}).get("iters", 20000)
    if model == "b1" and seed == 0 and "--iters" not in extra:
        iters = (
            json.load(open(os.path.join(RUNS, "b1_s0", "config.json")))["iters"]
            if os.path.exists(os.path.join(RUNS, "b1_s0", "config.json"))
            else 20000
        )
    infer = d.get("infer_mode", {}).get("mode", "whole")
    run = f"{model}_s{seed}"
    return [
        PY,
        "scripts/train.py",
        "--cache",
        os.path.join(CACHE, "fives"),
        "--split",
        SPLIT,
        "--out",
        os.path.join(RUNS, run),
        "--seed",
        seed,
        "--iters",
        iters,
        "--infer",
        infer,
        "--resume",
        "--accum",
        ACCUM,
        "--workers",
        LOADER_WORKERS,
        *model_flags(model),
        *extra,
    ]


GPUS = [g for g in os.environ.get("TN_GPUS", "").split(",") if g.strip()]


def train_many(jobs, parallel):
    jobs = [j for j in jobs if not done(f"{j[0]}_s{j[1]}")]
    queue, running, failed = list(jobs), [], []
    while queue or running:
        while queue and len(running) < parallel:
            model, seed, extra = queue.pop(0)
            run = f"{model}_s{seed}"
            os.makedirs(os.path.join(RUNS, run), exist_ok=True)
            env = dict(os.environ)
            gpu = None
            if GPUS:
                gpu = min(GPUS, key=lambda g: sum(1 for r in running if r[2] == g))
                env["CUDA_VISIBLE_DEVICES"] = gpu
            log = open(os.path.join(RUNS, run, "stdout.txt"), "a")
            cmd = [str(c) for c in train_cmd(model, seed, extra)]
            print(time.strftime("%H:%M:%S"), f"[GPU {gpu}]" if gpu else "", "+", " ".join(cmd), flush=True)
            running.append(
                (run, subprocess.Popen(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, env=env), gpu)
            )
        time.sleep(5)
        for r in list(running):
            if r[1].poll() is not None:
                running.remove(r)
                print(
                    time.strftime("%H:%M:%S"),
                    ("FAILED " if r[1].returncode else "finished ") + r[0],
                    flush=True,
                )
                if r[1].returncode:
                    failed.append(r[0])
    if failed:
        sys.exit(f"training failed: {failed}; see runs/<run>/stdout.txt, then rerun the same stage to resume")


def eval_val(run):
    if not os.path.exists(os.path.join(RUNS, run, "eval", "fives_val.csv")):
        sh(
            [
                PY,
                "scripts/evaluate.py",
                "run",
                "--run",
                os.path.join(RUNS, run),
                "--cache",
                os.path.join(CACHE, "fives"),
                "--split",
                SPLIT,
                "--ids",
                "val",
                "--name",
                "fives_val",
            ]
        )


def have(cache):
    return os.path.exists(os.path.join(CACHE, cache, "index.json"))


def stage_data(a):
    for name, folder in DATASETS:
        root = os.path.join(RAW, folder)
        if not os.path.isdir(root):
            print(f"skip {name}: {root} not found")
            continue
        if have(name):
            continue
        sh([PY, "scripts/make_targets.py", "--dataset", name, "--root", root, "--dry_run"])
        sh(
            [
                PY,
                "scripts/make_targets.py",
                "--dataset",
                name,
                "--root",
                root,
                "--out",
                os.path.join(CACHE, name),
            ]
        )
    if not have("synthetic"):
        sh(
            [
                PY,
                "scripts/make_targets.py",
                "--dataset",
                "synthetic",
                "--out",
                os.path.join(CACHE, "synthetic"),
                "--n_train",
                "0",
                "--n_val",
                "0",
                "--n_test",
                "50",
            ]
        )
    diag = [
        os.path.join(dp, f)
        for dp, _, fs in os.walk(os.path.join(RAW, "STARE"))
        for f in fs
        if f == "all-mg-codes.txt"
    ]
    if have("stare") and diag:
        sh(
            [
                PY,
                "scripts/make_stare_groups.py",
                "--diagnoses",
                diag[0],
                "--cache",
                os.path.join(CACHE, "stare"),
            ]
        )
    if have("fives") and have("idrid") and not have("stress"):
        sh(
            [
                PY,
                "scripts/make_lesion_stress.py",
                "--fives",
                os.path.join(CACHE, "fives"),
                "--split",
                SPLIT,
                "--idrid",
                os.path.join(CACHE, "idrid"),
                "--out",
                os.path.join(CACHE, "stress"),
                "--clean_out",
                os.path.join(CACHE, "stress_clean"),
            ]
        )
    for c, ids in (
        ("fives", "test"),
        ("stare", "all"),
        ("chase_db1", "all"),
        ("hrf", "all"),
        ("drive", "test"),
        ("rite", "test"),
        ("stress", "all"),
        ("stress_clean", "all"),
        ("synthetic", "test"),
    ):
        if have(c):
            sh(
                [
                    PY,
                    "scripts/evaluate.py",
                    "gtcache",
                    "--cache",
                    os.path.join(CACHE, c),
                    "--ids",
                    ids,
                    "--split",
                    SPLIT,
                ]
            )
    if have("fives"):  # validation GT cache for gates
        sh(
            [
                PY,
                "scripts/evaluate.py",
                "gtcache",
                "--cache",
                os.path.join(CACHE, "fives"),
                "--ids",
                "val",
                "--split",
                SPLIT,
            ]
        )
    caches = [
        os.path.join(CACHE, c) for c in ("fives", "stare", "chase_db1", "hrf", "drive", "rite") if have(c)
    ]
    if caches:
        sh([PY, "scripts/camera_scale.py", "--caches", *caches])
    if have("fives"):
        sh(
            [
                PY,
                "scripts/sheets.py",
                "targets",
                "--cache",
                os.path.join(CACHE, "fives"),
                "--split",
                SPLIT,
                "--n",
                "2",
            ]
        )
    if have("stress"):
        sh([PY, "scripts/sheets.py", "stress", "--cache", os.path.join(CACHE, "stress"), "--n", "5"])
    if have("rite"):
        sh([PY, "scripts/sheets.py", "rite", "--cache", os.path.join(CACHE, "rite"), "--n", "2"])
    print(
        "Now look at sheets/ (radii 1-8 px, crossing markers on A/V crossings, no ends mid-vessel, no lesion halo)."
    )


def stage_checks(a):
    out = os.path.join(ROOT, "results_eval")
    os.makedirs(out, exist_ok=True)
    for c in ("stare", "chase_db1"):
        if have(c):
            sh(
                [
                    PY,
                    "scripts/target_agreement.py",
                    "observers",
                    "--cache",
                    os.path.join(CACHE, c),
                    "--out",
                    os.path.join(out, f"agreement_{c}.json"),
                ]
            )
    if have("drive"):
        sh(
            [
                PY,
                "scripts/target_agreement.py",
                "observers",
                "--cache",
                os.path.join(CACHE, "drive"),
                "--ids",
                ",".join(f"test_{i:02d}" for i in range(1, 21)),
                "--out",
                os.path.join(out, "agreement_drive.json"),
            ]
        )
    sh(
        [
            PY,
            "scripts/target_agreement.py",
            "structure",
            "--cache",
            os.path.join(CACHE, "fives"),
            "--split",
            SPLIT,
            "--out",
            os.path.join(out, "v2_vs_structure_tensor.json"),
        ]
    )
    sh(
        [
            PY,
            "scripts/target_agreement.py",
            "classes",
            "--cache",
            os.path.join(CACHE, "fives"),
            "--split",
            SPLIT,
            "--out",
            os.path.join(out, "target_classes.json"),
        ]
    )
    print(
        "If any check fails: stop the GPU queue, fix the target code, rerun Gate 1, log in DECISIONS.md and re-tag."
    )


def stage_b1(a):
    train_many([("b1", 0, ["--val_both_modes"])], 1)
    sh([PY, "scripts/gates.py", "gate2", "--run", os.path.join(RUNS, "b1_s0")])
    if decisions().get("gate2", {}).get("verdict", "").startswith("STOP"):
        sys.exit("Gate 2 failed: fix preprocessing and rerun B1 before anything else.")
    sh([PY, "scripts/gates.py", "infer_mode", "--run", os.path.join(RUNS, "b1_s0")])
    if not decisions().get("short_training"):
        sh([PY, "scripts/gates.py", "short", "--run", os.path.join(RUNS, "b1_s0")], check=False)
    if decisions().get("short_training", {}).get("iters") == 12000:
        print(
            "Shorter-training rule applies: every remaining run uses 12,000 iterations; B1 seed 0 is rerun at 12,000 "
            "in the spare lane (slot 7)."
        )


def a5_run():
    return "a5_s0"


def stage_queue0(a):
    """Slots 1-2, then Gate 3 (with the A5' fallback), head check and the A11 decision."""
    train_many([("a5", 0, []), ("a2", 0, []), ("a6", 0, []), ("b3", 0, [])], a.parallel)
    for r in ("a5_s0", "a2_s0", "a6_s0", "b3_s0"):
        eval_val(r)
    d = decisions()
    if "gate3" not in d:
        sh([PY, "scripts/gates.py", "gate3"])
    if not decisions().get("gate3", {}).get("pass_") and "gate3_fallback" not in decisions():
        print(
            "Gate 3 failed: slot 3 trains the fallback A5' (one refinement step, l_min = 8) with B1 seed 1."
        )
        train_many([("a5fb", 0, []), ("b1", 1, [])], a.parallel)
        eval_val("a5fb_s0")
        sh([PY, "scripts/gates.py", "gate3_fallback"])
        if decisions()["gate3_fallback"]["replace"]:
            for m in ("a5", "a6"):
                if os.path.isdir(os.path.join(RUNS, f"{m}_s0")):
                    os.rename(os.path.join(RUNS, f"{m}_s0"), os.path.join(RUNS, f"{m}orig_s0"))
            os.rename(os.path.join(RUNS, "a5fb_s0"), os.path.join(RUNS, "a5_s0"))
    if not os.path.exists(os.path.join(RUNS, a5_run(), "head_check.json")):
        sh(
            [
                PY,
                "scripts/evaluate.py",
                "run",
                "--run",
                os.path.join(RUNS, a5_run()),
                "--cache",
                os.path.join(CACHE, "fives"),
                "--split",
                SPLIT,
                "--ids",
                "val",
                "--name",
                "fives_val",
                "--head_check",
            ]
        )
    if "a11" not in decisions():
        sh([PY, "scripts/gates.py", "a11"])
    sh([PY, "scripts/gates.py", "efficiency"])


def stage_seeds(a):
    """Slots 3-5, then slot 6 (A4 + A7) in the same queue so a free GPU lane never waits."""
    train_many(
        [
            ("b1", 1, []),
            ("a5", 1, []),
            ("b3", 1, []),
            ("a5", 2, []),
            ("b1", 2, []),
            ("b3", 2, []),
            ("a4", 0, []),
            ("a7", 0, []),
        ],
        a.parallel,
    )


def stage_probe(a):
    import shutil

    jobs = []
    for m in ("b1", "a5"):
        out = os.path.join(RUNS, "_probe", m)
        shutil.rmtree(out, ignore_errors=True)
        cmd = [
            PY,
            "scripts/train.py",
            "--cache",
            os.path.join(CACHE, "fives"),
            "--split",
            SPLIT,
            "--out",
            out,
            "--iters",
            "60",
            "--val_every",
            "60",
            "--warmup",
            "10",
            "--max_val",
            "2",
            "--log_every",
            "10",
            "--accum",
            str(ACCUM),
            "--workers",
            str(LOADER_WORKERS),
            *MODELS[m],
        ]
        env = dict(os.environ)
        if GPUS:
            env["CUDA_VISIBLE_DEVICES"] = GPUS[0]
        print("+", " ".join(cmd), flush=True)
        jobs.append((m, out, subprocess.Popen(cmd, cwd=ROOT, env=env)))
    for m, out, p in jobs:
        if p.wait():
            sys.exit(f"probe {m} failed")
        s = json.load(open(os.path.join(out, "val_summary.json")))
        print(
            f"PROBE {m}: {s['sec_per_it']:.2f} s/it with B1 and A5 sharing one GPU, peak {s.get('peak_mem_gb', 0):.1f} GB "
            f"-> about {s['sec_per_it'] * 20000 / 3600:.1f} h per 20,000 iterations (first iterations include warm-up)"
        )


def stage_ablations(a):
    train_many([("a4", 0, []), ("a7", 0, [])], a.parallel)


def stage_spare(a):
    """Slot 7, the spare lane, in priority order."""
    d = decisions()
    jobs = []
    if d.get("short_training", {}).get("iters") == 12000:
        b = os.path.join(RUNS, "b1_s0")
        if (
            os.path.exists(os.path.join(b, "config.json"))
            and json.load(open(os.path.join(b, "config.json")))["iters"] != 12000
        ):
            os.rename(b, os.path.join(RUNS, "b1_s0_20k"))
        jobs.append(("b1", 0, ["--iters", 12000]))
    if d.get("gate3_fallback", {}).get("replace"):
        jobs.append(("a6", 0, []))  # A6 rerun with the A5' settings
    if d.get("a11", {}).get("run"):
        jobs.append(("a11", 0, []))
    train_many(jobs, a.parallel)  # phase 1: B1 s0 at 12k, A6 rerun, A11
    for r in ("a5_s0", "a5_s1", "a5_s2", "a2_s0", "a6_s0"):
        eval_val(r)
    if "extra_seeds" not in decisions():
        sh([PY, "scripts/gates.py", "seeds"])
    e = decisions().get("extra_seeds", {})
    jobs = [("a2", s_, []) for s_ in (1, 2) if e.get("a2")] + [("a6", s_, []) for s_ in (1, 2) if e.get("a6")]
    jobs.append(("b7", 0, []))
    if decisions().get("gate3", {}).get("pass_"):
        jobs.append(("b2", 0, []))  # B2 is dropped if Gate 3 failed
    else:
        print("B2 dropped (Gate 3 failed; plan section 4).")
    train_many(jobs, a.parallel)


def stage_b8(a):
    for s_ in (0, 1, 2):
        sh(
            [
                PY,
                "scripts/b8_gap_closing.py",
                "--run",
                os.path.join(RUNS, f"b1_s{s_}"),
                "--out",
                os.path.join(RUNS, f"b8_s{s_}"),
            ]
        )


def stage_step5(a):
    sh([PY, "scripts/mechanism_tests.py", "--run", os.path.join(RUNS, "a5_s0"), "--seeds", "8000-8009"])


def stage_freeze(a):
    sh([PY, "scripts/freeze.py"])
    sh([PY, "scripts/near_duplicates.py", "--cache", os.path.join(CACHE, "fives"), "--split", SPLIT])


def stage_test(a):
    if not os.path.exists(os.path.join(ROOT, "frozen_runs.json")):
        sys.exit("freeze first")
    frozen = [r["run"] for r in json.load(open(os.path.join(ROOT, "frozen_runs.json")))["runs"]]
    main_models = ("b1", "b3", "a5", "a11", "b8")
    for run in frozen:
        model = run.rsplit("_s", 1)[0]
        cohorts = [
            ("fives", "test", "fives_test", []),
            ("synthetic", "test", "synthetic_test", []),
            ("stress", "all", "stress", []),
            ("stress_clean", "all", "stress_clean", ["--pairs_of", os.path.join(CACHE, "stress")]),
        ]
        if model in main_models:
            cohorts += [
                ("stare", "all", "stare", []),
                ("chase_db1", "all", "chase_db1", []),
                ("hrf", "all", "hrf", []),
                ("drive", "test", "drive_test", []),
                ("rite", "test", "rite", []),
                ("idrid", "all", "idrid", ["--lesion_cohort"]),
            ]
        for cache, ids, name, extra in cohorts:
            if have(cache) and not os.path.exists(os.path.join(RUNS, run, "eval", f"{name}.csv")):
                sh(
                    [
                        PY,
                        "scripts/evaluate.py",
                        "run",
                        "--run",
                        os.path.join(RUNS, run),
                        "--cache",
                        os.path.join(CACHE, cache),
                        "--ids",
                        ids,
                        "--split",
                        SPLIT,
                        "--name",
                        name,
                        *extra,
                    ]
                )
    for c in ("stare", "chase_db1", "drive"):
        if have(c):
            sh(
                [
                    PY,
                    "scripts/evaluate.py",
                    "observer2",
                    "--cache",
                    os.path.join(CACHE, c),
                    "--ids",
                    "test" if c == "drive" else "all",
                    "--name",
                    c,
                ]
            )


def stage_step7(a):
    for run in ("a5_s0", "b3_s0"):
        R = os.path.join(RUNS, run)
        sh(
            [
                PY,
                "scripts/analyze.py",
                "errors",
                "--run",
                R,
                "--cache",
                os.path.join(CACHE, "fives"),
                "--name",
                "fives_test",
            ]
        )
        if have("stress"):
            sh(
                [
                    PY,
                    "scripts/analyze.py",
                    "errors",
                    "--run",
                    R,
                    "--cache",
                    os.path.join(CACHE, "stress"),
                    "--name",
                    "stress",
                ]
            )
    R = os.path.join(RUNS, "a5_s0")
    if have("idrid"):
        sh(
            [
                PY,
                "scripts/analyze.py",
                "haemorrhage",
                "--run",
                R,
                "--cache",
                os.path.join(CACHE, "idrid"),
                "--name",
                "idrid",
            ]
        )
    for name in ("synthetic_test", "rite"):
        if os.path.exists(os.path.join(R, "eval", f"{name}_crossings.csv")):
            sh([PY, "scripts/analyze.py", "crossings", "--run", R, "--name", name])
    sh([PY, "scripts/analyze.py", "ends", "--run", R, "--name", "fives_test"])
    if have("stress"):
        sh([PY, "scripts/analyze.py", "zones", "--run", R, "--stress", os.path.join(CACHE, "stress")])


def stage_stats(a):
    sh([PY, "scripts/compare.py"])
    sh([PY, "scripts/clinical.py", "--models", "b1,b3,a5"])
    sh([PY, "scripts/tables.py"])


def stage_b2(a):
    train_many([("b2", s_, []) for s_ in (0, 1, 2)], a.parallel)


def stage_b2eval(a):
    sh([PY, "scripts/freeze.py", "--pattern", "b2_s*", "--out", os.path.join(ROOT, "frozen_runs_b2.json")])
    frozen = [r["run"] for r in json.load(open(os.path.join(ROOT, "frozen_runs_b2.json")))["runs"]]
    cohorts = [
        ("fives", "test", "fives_test", []),
        ("synthetic", "test", "synthetic_test", []),
        ("stress", "all", "stress", []),
        ("stress_clean", "all", "stress_clean", ["--pairs_of", os.path.join(CACHE, "stress")]),
    ]
    for run in frozen:
        for cache, ids, name, extra in cohorts:
            if have(cache) and not os.path.exists(os.path.join(RUNS, run, "eval", f"{name}.csv")):
                sh(
                    [
                        PY,
                        "scripts/evaluate.py",
                        "run",
                        "--run",
                        os.path.join(RUNS, run),
                        "--cache",
                        os.path.join(CACHE, cache),
                        "--ids",
                        ids,
                        "--split",
                        SPLIT,
                        "--name",
                        name,
                        *extra,
                    ]
                )


def stage_b2ext(a):
    """Each frozen B2 run once on STARE and CHASE_DB1 (scored against observer 1."""
    frozen = [r["run"] for r in json.load(open(os.path.join(ROOT, "frozen_runs_b2.json")))["runs"]]
    cohorts = [
        ("stare", "all", "stare", []),
        ("chase_db1", "all", "chase_db1", []),
        ("hrf", "all", "hrf", []),
        ("idrid", "all", "idrid", ["--lesion_cohort"]),
    ]
    for run in frozen:
        for cache, ids, name, extra in cohorts:
            if have(cache) and not os.path.exists(os.path.join(RUNS, run, "eval", f"{name}.csv")):
                sh(
                    [
                        PY,
                        "scripts/evaluate.py",
                        "run",
                        "--run",
                        os.path.join(RUNS, run),
                        "--cache",
                        os.path.join(CACHE, cache),
                        "--ids",
                        ids,
                        "--split",
                        SPLIT,
                        "--name",
                        name,
                        *extra,
                    ]
                )


EXTRA = [(m, s_) for m in ("a4", "a7", "a11", "b7") for s_ in (1, 2)]  # DECISIONS 25: exactly these 8 runs


def stage_extra(a):
    train_many([(m, s_, []) for m, s_ in EXTRA], a.parallel)


def stage_extraeval(a):
    out = os.path.join(ROOT, "frozen_runs_extra.json")
    sh([PY, "scripts/freeze.py", "--pattern", ",".join(f"{m}_s{s_}" for m, s_ in EXTRA), "--out", out])
    frozen = [r["run"] for r in json.load(open(out))["runs"]]
    if sorted(frozen) != sorted(f"{m}_s{s_}" for m, s_ in EXTRA):
        sys.exit(f"expected the 8 DECISIONS 25 runs, froze {frozen}")
    cohorts = [
        ("fives", "test", "fives_test", []),
        ("synthetic", "test", "synthetic_test", []),
        ("stress", "all", "stress", []),
        ("stress_clean", "all", "stress_clean", ["--pairs_of", os.path.join(CACHE, "stress")]),
    ]
    for run in frozen:
        for cache, ids, name, extra in cohorts:
            if have(cache) and not os.path.exists(os.path.join(RUNS, run, "eval", f"{name}.csv")):
                sh(
                    [
                        PY,
                        "scripts/evaluate.py",
                        "run",
                        "--run",
                        os.path.join(RUNS, run),
                        "--cache",
                        os.path.join(CACHE, cache),
                        "--ids",
                        ids,
                        "--split",
                        SPLIT,
                        "--name",
                        name,
                        *extra,
                    ]
                )


def main():
    stages = dict(
        data=stage_data,
        checks=stage_checks,
        b1=stage_b1,
        queue0=stage_queue0,
        seeds=stage_seeds,
        ablations=stage_ablations,
        spare=stage_spare,
        probe=stage_probe,
        b8=stage_b8,
        step5=stage_step5,
        freeze=stage_freeze,
        test=stage_test,
        step7=stage_step7,
        stats=stage_stats,
        b2=stage_b2,
        b2eval=stage_b2eval,
        b2ext=stage_b2ext,
        extra=stage_extra,
        extraeval=stage_extraeval,
    )
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=list(stages))
    ap.add_argument("--parallel", type=int, default=2)
    ap.add_argument("--gpus", default=None, help="comma-separated GPU ids, e.g. 0,1 (or env TN_GPUS)")
    ap.add_argument(
        "--loader_workers", type=int, default=None, help="DataLoader workers per training (default 4)"
    )
    ap.add_argument(
        "--accum",
        type=int,
        default=None,
        help="gradient accumulation steps (batch 8 = 8/accum per micro-batch); use 2-4 on a 6-8 GB GPU",
    )
    a = ap.parse_args()
    global ACCUM, GPUS, LOADER_WORKERS
    if a.loader_workers:
        LOADER_WORKERS = a.loader_workers
    if a.gpus:
        GPUS = [g for g in a.gpus.split(",") if g.strip()]
    if a.accum:
        ACCUM = a.accum
    stages[a.stage](a)


if __name__ == "__main__":
    main()
