"""
Settings for the MS-vs-HC raw-gaze time-series classification (decision 2026-12-01).
Everything the analysis depends on is set here; nothing in the existing pipeline is changed.
"""
import os
import sys

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import pipeline_config as pc  # noqa: E402 (needs REPO_ROOT on the path)

# ---------------- data ----------------
ANNOTATION_METHOD = "model_based"
# Defaults for a standalone run; run_full_pipeline.py passes its own method/date (--method/--date).
STAGE1_DATE = "11_11_26"  # SDMT_annotated_gaze_11_11_26_model (inside Noam_M/12_11_26/)
PANELS = ["0", "i1", "l4", "a3", "a5", "l3"]

# Stage 1 folder name -> class label (1 = MS)
GROUP = {"HC": 0, "pwMS": 1}
GROUP_NAME = {0: "HC", 1: "MS"}


def stage1_dir():
    return pc.annotated_gaze_dir(ANNOTATION_METHOD, STAGE1_DATE)


# Results folder override (--out; decision Noam 2026-12-01: data from 12_11_26, results
# into 01_12_26). None = the date folder holding the Stage 1 run.
OUTPUT_ROOT = None


def run_root():
    """Where this run's results (and the scores table it reads) live: OUTPUT_ROOT if set,
    else <Noam_M>/12_11_26 - the date folder holding this Stage 1 run."""
    return OUTPUT_ROOT or pc.stage1_date_root(ANNOTATION_METHOD, STAGE1_DATE)


def scores_csv():
    return os.path.join(run_root(), "behavior_scores", "all_scores.csv")


def demographics_xlsx():
    return pc.BEHAVIORAL_SUMMARY_XLSX


def output_dir(dry_run=False):
    out = os.path.join(run_root(), "analysis_results", "gaze_time_series_classification")
    # A dry run never writes into the full run's folder (no silent clobbering of results)
    return os.path.join(out, "dry_run") if dry_run else out


# ---------------- signal ----------------
SAMPLING_RATE_HZ = 600            # Stage 1 rate (uniform 1667 us steps, checked 2026-12-01)
TARGET_RATE_HZ = 300              # after downsampling
# Savitzky-Golay velocity: 2nd-order polynomial over ~20 ms (13 samples at 600 Hz), the
# filter used for eye-movement velocity by Nystrom & Holmqvist (2010), Behav Res Methods
# 42(1):188-204.
SG_WINDOW_SAMPLES = 13
SG_POLYORDER = 2

WINDOW_SECONDS = 2.0
WINDOW_SAMPLES = int(WINDOW_SECONDS * TARGET_RATE_HZ)   # 600
MAX_MISSING_FRACTION = 0.20       # keep windows with <= 20% missing samples

# ---------------- validation ----------------
SEED = 20261201
OUTER_FOLDS = 5
OUTER_REPEATS = 10
INNER_FOLDS = 3
N_PERMUTATIONS = 1000
N_BOOTSTRAP = 2000

# ---------------- models ----------------
# MiniRocket's RidgeClassifierCV range (1e-3..1e3), widened to 1e5 because the dry run chose
# the top value - a widened grid shows whether the optimum lies beyond it.
RIDGE_ALPHAS = [10.0 ** k for k in range(-3, 6)]
MINIROCKET_N_KERNELS = 10_000                        # aeon default

INCEPTION_N_ENSEMBLE = 5          # Ismail Fawaz et al. (2020): ensemble of 5
INCEPTION_MAX_EPOCHS = 200
INCEPTION_PATIENCE = 20           # early stopping on a participant-held-out validation split
INCEPTION_BATCH_SIZE = 64
# InceptionTime has no sample weights, so participants are equalized by training on the
# same number of windows from each (sampled without replacement; all if fewer).
INCEPTION_WINDOWS_PER_PARTICIPANT = 40
# Outer repeats InceptionTime is run for (MiniRocket uses all 10). Provisional: 1 repeat
# (5 folds x 5 networks) - on this CPU-only 8 GB machine 10 repeats = 250 network fits,
# i.e. days. Revisit once a timed run exists (run_log.txt prints InceptionTime minutes).
INCEPTION_REPEATS = 1

# ---------------- local files (inside this folder; git-ignored) ----------------
# The share drops mid-run, so the window cache and per-fold checkpoints live locally, and
# results fall back to a local folder if the share is unavailable when they are saved.
LOCAL_DIR = os.path.dirname(os.path.abspath(__file__))


def local_dir(name, dry_run=False):
    """_<name>_<method>_<Stage 1 date>[_dry_run]: the window cache and fold checkpoints are
    only checked against the participant list / fold, so they are kept per Stage 1 run."""
    path = os.path.join(LOCAL_DIR, f"_{name}_{ANNOTATION_METHOD}_{STAGE1_DATE}{'_dry_run' if dry_run else ''}")
    os.makedirs(path, exist_ok=True)
    return path


# Python of the gaze_tsc env (aeon + TensorFlow) - run_full_pipeline.py launches run.py with it.
TSC_PYTHON = os.environ.get("GAZE_TSC_PYTHON", "/opt/anaconda3/envs/gaze_tsc/bin/python")

# ---------------- dry run ----------------
DRY_RUN_N_PER_GROUP = 5           # 10 participants
DRY_RUN_N_PERMUTATIONS = 20
DRY_RUN_REPEATS = 1
