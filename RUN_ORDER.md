# Run order

## Before running

Set up the files as described in README.md and install the packages in requirements.txt. Every command below is run
from the repository root, for example:

```
MPLBACKEND=Agg python scripts/run_plan.py data 2>&1 | tee logs_data.txt
```

MPLBACKEND=Agg saves figures to files instead of opening plot windows. Every step skips work that is already finished,
and a training that was interrupted resumes from its last checkpoint, so a step can simply be started again.

`run_plan.py` runs two trainings at once by default (`--parallel 2`). `--gpus 0,1 --parallel 4` spreads four trainings
over two GPUs. One training needs about 3.6 GB of GPU memory; on a 6-8 GB GPU add `--accum 2` (the batch stays 8, it is
split into two micro-batches). No other setting needs to be changed to reproduce the paper.

Times below are measured training times on one NVIDIA A30 (24 GB) with two trainings sharing the GPU; they vary with
the load on the GPU. Each model is trained with three seeds (0, 1, 2).

## 1. Data and checks

| Command | What it does | Time |
| --- | --- | --- |
| `python scripts/run_plan.py data` | Preprocessing caches at a 960 px field of view with the orientation and radius targets, FIVES split, STARE groups, IDRiD lesion cohort, lesion stress cohort with its clean pairs, synthetic test set, ground-truth metric cache, camera scale | a few hours on CPU (not timed) |
| `python scripts/run_plan.py checks` | Observer agreement, targets against a structure-tensor estimate, per-class target statistics | under an hour (not timed) |

## 2. Training

Run in this order; later steps read the gate decisions that earlier steps write to `configs/decisions.json`.

| Command | Trains | Time per training |
| --- | --- | --- |
| `python scripts/run_plan.py b1` | B1 seed 0, then Gate 2 | B1: about 1-2 h |
| `python scripts/run_plan.py queue0` | A5, A2, A6, B3 at seed 0, then Gate 3 | A5: about 4-7 h; A2: 1.5-3.5 h; A6: 3-7 h; B3: 1.5-3.5 h |
| `python scripts/run_plan.py seeds` | Seeds 1 and 2 of B1, A5, B3; A4 and A7 at seed 0 | A4: 2-7 h; A7: 2-7 h |
| `python scripts/run_plan.py spare` | A11 seed 0, seeds 1 and 2 of A2 and A6, B7 (FR-UNet) seed 0 | A11: 2-6 h; B7: 3-4 h |
| `python scripts/run_plan.py step5` | Mechanism tests of the completion operator with A5's predicted orientations | minutes |

## 3. Freeze and test

| Command | What it does | Time |
| --- | --- | --- |
| `python scripts/run_plan.py freeze` | Checks every run and writes `frozen_runs.json` (checkpoint hashes, thresholds fixed on validation), near-duplicate check | minutes |
| `python scripts/run_plan.py b8` | B8 from the saved predictions of B1's three seeds (no training) | minutes |
| `python scripts/run_plan.py test` | The single test pass: every frozen model once on its cohorts | several hours (not timed) |
| `python scripts/run_plan.py step7` | Error types, crossings, ends, lesion false positives | not timed |
| `python scripts/run_plan.py stats` | Paired bootstrap and Holm on the four primary comparisons | minutes |

## 4. Added after the test pass

These steps were added after the test pass (DECISIONS 21-25) and are labelled that way in every table.

| Command | What it does | Time |
| --- | --- | --- |
| `python scripts/run_plan.py b2` | B2 (U-Net + clDice), three seeds | about 2 h per training |
| `python scripts/run_plan.py b2eval`, `b2ext` | Freezes B2 in `frozen_runs_b2.json`; evaluates it once on FIVES, the synthetic set, the lesion cohort, then STARE, CHASE_DB1, HRF and IDRiD | a few hours (not timed) |
| `python scripts/run_plan.py extra` | Seeds 1 and 2 of A4, A7, A11 and B7 (8 trainings) | as in step 2 |
| `python scripts/run_plan.py extraeval` | Freezes them in `frozen_runs_extra.json` and evaluates each once | a few hours (not timed) |

## 5. Tables and figures

Needs the finished `runs/` folders; nothing is trained.

```
python scripts/make_all.py            # every paper and supplementary table and figure
python scripts/make_all.py --cost     # also the cost table (needs a GPU)
python scripts/export_images.py       # resultant image for every evaluated image
```

Outputs go to `results_eval/paper/` and `results_eval/supplement/`. `python scripts/supplement.py <step>` runs one part
(`checks`, `coverage`, `stats`, `sweep`, `figures`, `cost`, `release`).

## Total

About 100 GPU hours of training for all 30 trainings (ten models, three seeds each) on one A30, plus the evaluation. Trainings within a step are
independent and can be split across several GPUs.
