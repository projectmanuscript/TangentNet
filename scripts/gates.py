"""Gates and compute decisions."""

import argparse
import datetime
import glob
import json
import os

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEC_JSON = os.path.join(ROOT, "configs", "decisions.json")
DEC_MD = os.path.join(ROOT, "DECISIONS.md")


def record(key, value, text):
    d = json.load(open(DEC_JSON)) if os.path.exists(DEC_JSON) else {}
    d[key] = value
    os.makedirs(os.path.dirname(DEC_JSON), exist_ok=True)
    json.dump(d, open(DEC_JSON, "w"), indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    with open(DEC_MD, "a") as f:
        f.write(f"\n- {datetime.date.today().isoformat()} [{key}] {text}\n")
    print(text)


def val_log(run):
    rows = [json.loads(l) for l in open(os.path.join(run, "log.jsonl"))]
    return pd.DataFrame([r for r in rows if "val_F1" in r])


def val_csv(runs, name):
    f = os.path.join(runs, name, "eval", "fives_val.csv")
    if not os.path.exists(f):
        raise SystemExit(f"missing {f}; run evaluate.py on validation first")
    return pd.read_csv(f).mean(numeric_only=True)


def gate2(a):
    s = json.load(open(os.path.join(a.run, "val_summary.json")))
    f1 = s["val_at_threshold"]["F1"]
    if f1 >= 0.89:
        v = "continue"
    elif f1 >= 0.88:
        v = "continue, noted"
    else:
        v = "STOP: check FOV mask, CLAHE, scale and threshold, fix, rerun B1"
    record("gate2", dict(F1=f1, verdict=v), f"Gate 2: B1 seed 0 validation F1 = {f1:.4f} -> {v}")


def infer_mode(a):
    df = val_log(a.run)
    if "val_F1_tiled" not in df:
        raise SystemExit("run was not trained with --val_both_modes")
    best = json.load(open(os.path.join(a.run, "val_summary.json")))["best"]["it"]
    r = df[df["it"] == best].iloc[-1]
    dF = abs(r["val_F1"] - r["val_F1_tiled"]) * 100
    dC = abs(r["val_clDice"] - r["val_clDice_tiled"]) * 100
    mode = "whole" if dF <= 0.1 and dC <= 0.2 else "tiled"
    record(
        "infer_mode",
        dict(mode=mode, dF1_points=dF, dclDice_points=dC),
        f"Inference mode: whole vs tiled differ by {dF:.2f} F1 and {dC:.2f} clDice points -> use {mode} everywhere",
    )


def short(a):
    df = val_log(a.run).set_index("it")
    last = df.index.max()
    if 10000 not in df.index:
        raise SystemExit("no validation at 10,000 iterations")
    dF = abs(df.loc[10000, "val_F1"] - df.loc[last, "val_F1"]) * 100
    dC = abs(df.loc[10000, "val_clDice"] - df.loc[last, "val_clDice"]) * 100
    use = dF <= 0.2 and dC <= 0.2
    record(
        "short_training",
        dict(iters=12000 if use else 20000, dF1=dF, dclDice=dC),
        f"Shorter training: 10k vs {last} differ by {dF:.2f} F1 / {dC:.2f} clDice points -> "
        + (
            "train remaining models for 12,000 iterations and rerun B1 seed 0 at that length"
            if use
            else "keep 20,000"
        ),
    )


def plan_settings():
    f = os.path.join(ROOT, "configs", "plan_settings.json")
    return json.load(open(f)) if os.path.exists(f) else {}


def gate3_conditions(A5, A2, A6):
    ratio = float(plan_settings().get("gate3_a6_extension_ratio", 1.20))
    c1 = (A5["clDice"] - A2["clDice"]) * 100 >= 1 or A5["betti0_err"] <= 0.85 * A2["betti0_err"]
    c2 = A5["extension_px"] <= A2["extension_px"]
    c3 = A6["extension_px"] > A5["extension_px"] * ratio
    c4 = abs(A5["F1"] - A2["F1"]) * 100 <= 0.3
    which = "clDice" if (A5["clDice"] - A2["clDice"]) * 100 >= 1 else "betti0_err"
    return dict(
        pass_=bool(c1 and c2 and c3 and c4),
        c1=bool(c1),
        c2=bool(c2),
        c3=bool(c3),
        c4=bool(c4),
        metric=which,
        a6_ratio=ratio,
    )


def gate3(a):
    A5, A2, A6 = (val_csv(a.runs, f"{m}_s0") for m in ("a5", "a2", "a6"))
    r = gate3_conditions(A5, A2, A6)
    record(
        "gate3",
        r,
        f"Gate 3: A5 vs A2 clDice/Betti-0 {r['c1']}, extension A5<=A2 {r['c2']}, A6 extension > {r['a6_ratio']:.2f} x A5 "
        f"{r['c3']}, F1 within 0.3 {r['c4']} -> "
        + (
            "PASS, continue the queue"
            if r["pass_"]
            else "FAIL: slot 3 trains the fallback A5' (--iters_prop 1 --l_min 8)"
        ),
    )


def gate3_fallback(a):
    A5f, A2, A6 = (val_csv(a.runs, f"{m}_s0") for m in ("a5fb", "a2", "a6"))
    r = gate3_conditions(A5f, A2, A6)
    r["replace"] = r["pass_"]
    record(
        "gate3_fallback",
        r,
        f"Gate 3 with A5' (one refinement step, l_min 8): {'PASS -> A5' + chr(39) + ' replaces A5 for seeds 1-2; A6 rerun with the same settings' if r['pass_'] else 'FAIL -> keep the original A5, stop tuning'}; B2 dropped",
    )


def a11(a):
    A5, B3 = val_csv(a.runs, "a5_s0"), val_csv(a.runs, "b3_s0")
    skip = (A5["clDice"] - B3["clDice"]) * 100 >= 1 or A5["betti0_err"] <= 0.85 * B3["betti0_err"]
    record(
        "a11",
        dict(run=not skip),
        "A11 decision: " + ("A5 beats B3 -> skip A11" if skip else "queue A11 at seed 0"),
    )


def seeds(a):
    vals = [val_csv(a.runs, f"a5_s{s}") for s in range(3)]
    df = pd.DataFrame(vals)
    g3 = json.load(open(DEC_JSON)).get("gate3", {}).get("metric", "clDice")
    sd_m, sd_e = df[g3].std(ddof=1), df["extension_px"].std(ddof=1)
    A2, A6, A5 = val_csv(a.runs, "a2_s0"), val_csv(a.runs, "a6_s0"), vals[0]
    gap2 = abs(A5[g3] - A2[g3])
    gap6 = A6["extension_px"] - A5["extension_px"]
    run2, run6 = (
        bool(gap2 < 2 * sd_m),
        bool(gap6 < 2 * sd_e),
    )
    record(
        "extra_seeds",
        dict(a2=run2, a6=run6, sd_metric=sd_m, sd_ext=sd_e),
        f"Extra seeds: A2 seeds 1-2 {'run' if run2 else 'not needed (1 seed)'} (gap {gap2:.4f} vs 2 SD {2 * sd_m:.4f}); "
        f"A6 seeds 1-2 {'run' if run6 else 'not needed (1 seed)'} (gap {gap6:.1f} vs 2 SD {2 * sd_e:.1f})",
    )


def efficiency(a):
    rows = []
    for d in sorted(glob.glob(os.path.join(a.runs, "*_s*"))):
        f = os.path.join(d, "val_summary.json")
        if os.path.exists(f):
            s = json.load(open(f))
            rows.append(
                dict(
                    run=os.path.basename(d),
                    sec_per_it=s.get("sec_per_it"),
                    peak_mem_gb=s.get("peak_mem_gb"),
                    parameters=s.get("parameters"),
                )
            )
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(ROOT, "results_eval", "efficiency.csv"), index=False)
    print(df.to_string(index=False))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument(
        "what",
        choices=["gate2", "infer_mode", "short", "gate3", "gate3_fallback", "a11", "seeds", "efficiency"],
    )
    ap.add_argument("--run")
    ap.add_argument("--runs", default=os.path.join(ROOT, "runs"))
    a = ap.parse_args()
    os.makedirs(os.path.join(ROOT, "results_eval"), exist_ok=True)
    dict(
        gate2=gate2,
        infer_mode=infer_mode,
        short=short,
        gate3=gate3,
        gate3_fallback=gate3_fallback,
        a11=a11,
        seeds=seeds,
        efficiency=efficiency,
    )[a.what](a)


if __name__ == "__main__":
    main()
