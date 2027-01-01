# TangentNet

## What TangentNet is

TangentNet is a retinal vessel segmentation model for colour fundus photographs that is built to keep the vessel tree
connected. A U-Net with a ResNet-34 encoder feeds a field head that predicts, for every pixel, vesselness *p*, vessel
orientation *o* (12 bins) and vessel radius *r*. Two completion steps (CGCP, calibre-gated completion propagation) then
refine the vessel logit along the predicted orientations. Each step averages the orientation evidence ahead of and
behind every pixel and takes the geometric mean of the two, so a pixel gets support only when there is vessel evidence
on both sides of it. The reach of the averaging grows with the predicted radius, and a small learned refiner turns the
support into a correction of the logit. This closes short breaks between vessel ends that face each other and leaves
true vessel ends where they are. The orientation and radius targets are computed from the ground-truth masks (skeleton
graph, junctions, radius), so no extra annotation is needed.

The repository also contains the baselines (U-Net, U-Net + clDice, U-Net + Skeleton Recall, FR-UNet and an
orientation-aware gap-closing post-process), the ablations and the full evaluation: overlap and topology metrics, error
types (breaks, extensions, false vessels), crossing and end recall, lesion false positives on an IDRiD lesion stress
cohort, external validation on STARE, CHASE_DB1 and HRF, paired bootstrap statistics with Holm correction, and the
scripts that produce every table and figure of the paper.

## What is in the repository

| Path | Content |
| --- | --- |
| `tangentnet/model.py` | U-Net ResNet-34 + field head (p, 12 orientation bins, radius) + completion refiner |
| `tangentnet/cgcp/propagation.py` | The completion (CGCP) operator |
| `tangentnet/targets/` | Orientation and radius targets: skeleton graph, junctions, radius, orientation bins |
| `tangentnet/preprocess/core.py` | Field of view, resampling to the 960 px scale, CLAHE |
| `tangentnet/losses.py` | BCE + soft Dice, orientation BCE, log-radius smooth-L1, Skeleton Recall, clDice |
| `tangentnet/data.py` | Cache format, patch sampling, augmentation that keeps the targets exact |
| `tangentnet/infer.py` | Whole-image and tiled inference |
| `tangentnet/metrics.py`, `tangentnet/eval/` | All metrics; error types; vessel density and branch count |
| `tangentnet/stats.py` | Paired bootstrap (images and seeds resampled), Holm, ICC |
| `tangentnet/synth.py` | Synthetic bench with exact targets |
| `tangentnet/datasets.py` | Dataset readers |
| `tangentnet/vessels.py` | Hessian orientation field and completion support used by B8 |
| `tangentnet/frunet.py` | FR-UNet (B7), adapted from the authors' code, MIT licence (see `THIRD_PARTY_LICENSES.md`) |
| `scripts/run_plan.py` | Runs the whole study step by step (see RUN_ORDER.md) |
| `scripts/train.py` | Training of every model (flags below) |
| `scripts/evaluate.py` | Evaluation of a trained model on a cohort |
| `scripts/b8_gap_closing.py` | B8: B1 + orientation-aware gap closing on B1's saved predictions (no training) |
| `scripts/make_all.py` | Regenerates every table and figure from the saved outputs |
| `scripts/export_images.py` | Resultant image for every evaluated image (B1, B2, B3, B8, A5), from the saved probability maps |
| `scripts/ieee_figures.py` | Paper figures in IEEE format, each its own PDF with a caption file |
| `scripts/method_panels.py`, `scripts/method_figure.py` | Method figure: real-data panels and the draw.io file built from them (`--style detailed` for the architecture view, `--pdf` to export) |
| `scripts/` (others) | One script per step of the study, called by `run_plan.py` |
| `configs/` | FIVES split (510 train / 90 validation / 200 test), STARE groups, plan settings, gate decisions |
| `frozen_runs.json`, `frozen_runs_b2.json`, `frozen_runs_extra.json` | Record of every evaluated run: checkpoint hash, threshold fixed on validation, training configuration |
| `results_eval/` | Small reference outputs of the checks (observer agreement, target checks, mechanism tests, near duplicates, camera scale, efficiency) |
| `DECISIONS.md` | Every decision taken during the study, in order (entries 21 onwards are after the test pass) |
| `tests/` | Unit tests (resume, rotation consistency, Betti counts, extension split, error types, clDice, bootstrap/Holm, readers) |
| `requirements.txt`, `requirements-lock.txt` | Main packages with the versions used; full pinned environment |

Models and the flags of `scripts/train.py` that define them:

| Run | Model | Flags |
| --- | --- | --- |
| B1 | U-Net | `--mode mask --prop none` |
| B2 | U-Net + clDice | `--mode mask --prop none --lam_cl 0.5` |
| B3 | U-Net + Skeleton Recall | `--mode mask --prop none --lam_sk 1.0` |
| B7 | FR-UNet | `--mode mask --prop none --backbone frunet --pretrained 0` |
| B8 | B1 + gap closing | no training, `scripts/b8_gap_closing.py` |
| A5 | TangentNet (full model) | `--mode multi --prop lifted` |
| A2 | heads only, no completion | `--mode multi --prop none` |
| A4 | single tangent instead of 12 bins | `--mode single --prop lifted` |
| A6 | one-sided support | `--mode multi --prop lifted --two_sided 0` |
| A7 | fixed reach | `--mode multi --prop lifted --radius_adaptive 0` |
| A11 | A5 + Skeleton Recall | `--mode multi --prop lifted --lam_sk 1.0` |

Every model is trained for 20,000 iterations with batch 8 (1,000 iterations of linear warm-up, then cosine decay), and
its threshold is chosen once on the FIVES validation set.

## Expected file structure

All paths are relative to the repository root, and every script is run from there. Folders marked "downloaded" are not
in the repository (see the next section); folders marked "created" are written by the scripts.

```
Root/
    README.md
    RUN_ORDER.md
    LICENSE
    requirements.txt
    requirements-lock.txt
    DECISIONS.md
    frozen_runs.json
    frozen_runs_b2.json
    frozen_runs_extra.json
    configs/
    tangentnet/
    scripts/
    tests/
    data/
        raw/                                  downloaded
            FIVES/
            STARE/
            CHASE_DB1/
            HRF/
            IDRiD/
            DRIVE/                            optional
            RITE/                             optional
    cache/                                    created by "run_plan.py data"
        fives/  stare/  chase_db1/  hrf/  idrid/  stress/  stress_clean/  synthetic/ ...
    runs/                                     created, one folder per model and seed
        b1_s0/  a5_s0/ ...                    checkpoints, log, threshold, eval/ and pred/
    results_eval/                             created (the small reference files are in the repository)
        paper/                                paper tables and figures
        supplement/                           supplementary tables and figures
```

The dataset readers (`tangentnet/datasets.py`) search each `data/raw/<dataset>` folder recursively and find files by
name, so the layout inside each folder can stay as it was downloaded. The file names they expect are listed at the top
of `tangentnet/datasets.py`.

## Downloads

Install the packages with `pip install -r requirements.txt` (Python 3.10; PyTorch 2.6 with CUDA 12.4 was used). For the
exact environment of the results use `pip install -r requirements-lock.txt`. Run `python -m pytest` to check the
installation.

Datasets (place as shown in the file structure):

| Dataset | Place in | Used for | Source |
| --- | --- | --- | --- |
| FIVES (800 images) | `data/raw/FIVES/` | training, validation and the main test set | https://figshare.com/articles/figure/FIVES_A_Fundus_Image_Dataset_for_AI-based_Vessel_Segmentation/19688169 |
| STARE (both observers' tracings and the diagnosis codes) | `data/raw/STARE/` | external test | https://cecas.clemson.edu/~ahoover/stare/ |
| CHASE_DB1 (both observers) | `data/raw/CHASE_DB1/` | external test | https://researchdata.kingston.ac.uk/96/ |
| HRF | `data/raw/HRF/` | external test | https://www5.cs.fau.de/research/data/fundus-images/ |
| IDRiD (segmentation part, lesion masks) | `data/raw/IDRiD/` | lesion stress cohort | https://ieee-dataport.org/open-access/indian-diabetic-retinopathy-image-dataset-idrid |
| DRIVE | `data/raw/DRIVE/` | optional | https://drive.grand-challenge.org/ |
| RITE (artery/vein labels for DRIVE) | `data/raw/RITE/` | optional | https://medicine.uiowa.edu/eye/rite-dataset |

Downloaded automatically on first use: the ImageNet weights of the ResNet-34 encoder (through
segmentation-models-pytorch). No dataset, checkpoint or prediction is redistributed here.

## Running the code

See [RUN_ORDER](RUN_ORDER.md) for the order in which to run the steps and how long each one takes.

## Licence

MIT, see [LICENSE](LICENSE). `tangentnet/frunet.py` keeps the MIT notice of FR-UNet (`THIRD_PARTY_LICENSES.md`).
