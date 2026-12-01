"""
Raw gaze -> fixed 2 s windows of (x velocity, y velocity, missing) at 300 Hz.

Input per panel: Stage 1's panel_<p>_annotated_gaze_data.csv (t, eye_horizontal,
eye_vertical; status/evt are ignored - no gazeNET labels are used) and
panel_<p>_interpolated_samples.csv, Stage 1's record of which samples were missing in the
raw recording (NaN, off-screen or outlier) and filled in by linear interpolation.
Those samples are the "missing" channel; their velocity is set to 0 so the straight-line
fill-in contributes no artificial movement.
"""
import os

import numpy as np
import pandas as pd
from scipy.signal import savgol_filter

from gaze_time_series_classification import config as cfg


def list_participants():
    """(participant, group label) for every Stage 1 participant in the analysis
    population: hard-coded exclusions (feature_pipeline.EXCLUDED_PARTICIPANTS) and
    DONTUSE folders removed - the 132 used everywhere else."""
    from feature_pipeline import EXCLUDED_PARTICIPANTS
    rows = []
    for folder, label in cfg.GROUP.items():
        group_dir = os.path.join(cfg.stage1_dir(), folder)
        for p in sorted(os.listdir(group_dir)):
            if os.path.isdir(os.path.join(group_dir, p)) and p not in EXCLUDED_PARTICIPANTS and "DONTUSE" not in p:
                rows.append({"participant": p, "folder": folder, "label": label})
    return pd.DataFrame(rows)


def panel_channels(folder, participant, panel):
    """(3, n) array at 300 Hz: x velocity, y velocity (screen units/s), missing (0/1);
    None if Stage 1 has no file for this panel (excluded there)."""
    base = os.path.join(cfg.stage1_dir(), folder, participant)
    gaze_path = os.path.join(base, f"panel_{panel}_annotated_gaze_data.csv")
    if not os.path.exists(gaze_path):
        return None
    gaze = pd.read_csv(gaze_path, usecols=["t", "eye_horizontal", "eye_vertical"])
    mask_path = os.path.join(base, f"panel_{panel}_interpolated_samples.csv")
    missing = (pd.read_csv(mask_path)["interpolated"].to_numpy().astype(bool) if os.path.exists(mask_path)
               else np.zeros(len(gaze), dtype=bool))
    xy = gaze[["eye_horizontal", "eye_vertical"]].to_numpy(dtype=float)
    missing |= np.isnan(xy).any(axis=1)
    if len(xy) < cfg.SG_WINDOW_SAMPLES:
        return None
    xy = pd.DataFrame(xy).interpolate(limit_direction="both").to_numpy()  # only if raw NaNs remain

    dt = np.median(np.diff(gaze["t"].to_numpy())) / 1e6  # Stage 1 t is in microseconds
    vel = savgol_filter(xy, cfg.SG_WINDOW_SAMPLES, cfg.SG_POLYORDER, deriv=1, delta=dt, axis=0)
    vel[missing] = 0.0

    step = cfg.SAMPLING_RATE_HZ // cfg.TARGET_RATE_HZ  # 2: the S-G filter already low-passes
    n = (len(vel) // step) * step
    vel_ds = vel[:n:step]
    missing_ds = missing[:n].reshape(-1, step).any(axis=1)  # missing if either source sample was
    return np.vstack([vel_ds.T, missing_ds[None, :].astype(float)]).astype(np.float32)


def build_windows(participants):
    """Non-overlapping 2 s windows; windows with > MAX_MISSING_FRACTION missing samples
    are dropped. Returns (X [n, 3, 600] float32, windows DataFrame, participant missing-
    rate DataFrame). The missing rate is over ALL samples of all the participant's panels
    (before any window is dropped) - the input of baseline (b)."""
    X_parts, meta, rates = [], [], []
    for row in participants.itertuples():
        n_missing = n_total = 0
        for panel in cfg.PANELS:
            ch = panel_channels(row.folder, row.participant, panel)
            if ch is None:
                continue
            n_missing += int(ch[2].sum())
            n_total += ch.shape[1]
            n_win = ch.shape[1] // cfg.WINDOW_SAMPLES
            if n_win == 0:
                continue
            w = ch[:, :n_win * cfg.WINDOW_SAMPLES].reshape(3, n_win, cfg.WINDOW_SAMPLES).transpose(1, 0, 2)
            miss = w[:, 2, :].mean(axis=1)
            keep = miss <= cfg.MAX_MISSING_FRACTION
            X_parts.append(w[keep])
            for i in np.flatnonzero(keep):
                meta.append({"participant": row.participant, "label": row.label, "panel": panel,
                             "window": int(i), "missing_fraction": float(miss[i])})
        rates.append({"participant": row.participant, "label": row.label,
                      "missing_rate": n_missing / n_total if n_total else np.nan, "n_samples": n_total})
        print(f"  {row.participant}: {sum(1 for m in meta if m['participant'] == row.participant)} windows",
              flush=True)
    X = np.concatenate(X_parts) if X_parts else np.empty((0, 3, cfg.WINDOW_SAMPLES), np.float32)
    return X, pd.DataFrame(meta), pd.DataFrame(rates)


def load_or_build_windows(participants, cache_dir):
    """Windows are cached (reading every Stage 1 CSV from the share is the slow part);
    the cache is rebuilt when the participant list differs."""
    path = os.path.join(cache_dir, "windows.npz")
    os.makedirs(cache_dir, exist_ok=True)
    if os.path.exists(path):
        z = np.load(path, allow_pickle=True)
        meta, rates = pd.DataFrame(z["meta"].item()), pd.DataFrame(z["rates"].item())
        if sorted(rates["participant"]) == sorted(participants["participant"]):
            print(f"Loaded cached windows: {path}")
            return z["X"], meta, rates
    X, meta, rates = build_windows(participants)
    np.savez(path, X=X, meta=np.array(meta.to_dict("list"), dtype=object),
             rates=np.array(rates.to_dict("list"), dtype=object))
    return X, meta, rates


def participant_covariates(participants, rates):
    """Baseline inputs: mean SDMT score over panels (behavior_scores/all_scores.csv),
    age and sex (the behavioral summary table), missing rate (from the masks)."""
    scores = pd.read_csv(cfg.scores_csv())
    sdmt = scores.groupby("Participant")["SDMT_Score"].mean().rename("sdmt")
    demo = pd.read_excel(cfg.demographics_xlsx())[["Patient_ID", "Age_Years", "Gender"]]
    demo = demo.drop_duplicates("Patient_ID").set_index("Patient_ID")
    out = participants[["participant", "label"]].copy()
    out["sdmt"] = out["participant"].map(sdmt)
    out["age"] = out["participant"].map(demo["Age_Years"])
    sex = out["participant"].map(demo["Gender"]).astype(str).str.strip().str.upper().str[:1]
    out["sex"] = sex.where(sex.isin(["F", "M"]))
    out["female"] = out["sex"].map({"F": 1.0, "M": 0.0})
    out["missing_rate"] = out["participant"].map(rates.set_index("participant")["missing_rate"])
    return out
