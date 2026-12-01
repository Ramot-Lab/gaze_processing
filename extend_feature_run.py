"""
Extend an existing feature run without recomputing it (decision Noam 2026-12-01, option b):
adds what that run never had, from tables that already exist, into a NEW sub-folder - the
run's own csvs/ and outputs are never overwritten.

  <run>/analysis_results/features/extended_<DD_MM_YY>/
      csvs/            trial/panel/participant_features.csv = the run's tables +
                       time_Ttrial_* (from the run's SDMT time partition,
                       sdmt_decomposition_*/gaze_partition/), *_cv features, Markov_PC1-3
                       from the digits-only n-transitions variant (fp.MARKOV_FEATURE_VARIANT)
      reliability/     reliability_summary.csv / .png
      correlations/    heatmaps (reduced = reliable only; heatmap exclusions blanked)
      PCA/<version>/   feature PCA, 3 versions (feature_pca.py)

Not possible from saved tables (need the full rerun): IPI, calibration, PSO duration / PSO
BCEA CVs (no per-PSO table saved in older runs). PSO-duration reliability, which has no
panel values, is taken from the live board's cache (same event split, A).

Usage: python extend_feature_run.py [<run root, e.g. /Volumes/Noam_M/12_11_26>] [--resume]
"""
import glob
import json
import os
import sys
from datetime import date

import numpy as np
import pandas as pd

import pipeline_config as pc
import feature_pipeline as fp
import feature_pca

ANNOTATION_METHOD = "model_based"


def extended_dir(features_dir, day=None):
    return os.path.join(features_dir, f"extended_{(day or date.today()).strftime('%d_%m_%y')}")


def latest_extended_dir(features_dir):
    found = sorted(glob.glob(os.path.join(features_dir, "extended_*")),
                   key=lambda p: pd.to_datetime(os.path.basename(p)[len("extended_"):], format="%d_%m_%y"))
    return found[-1] if found else None


def partition_tables(run_root):
    """Newest sdmt_decomposition_*/gaze_partition with both partition tables."""
    for d in sorted(glob.glob(os.path.join(run_root, "analysis_results", "sdmt_decomposition_*", "gaze_partition")),
                    reverse=True):
        t, p = os.path.join(d, "trial_time_partition.csv"), os.path.join(d, "panel_time_partition.csv")
        if os.path.exists(t) and os.path.exists(p):
            return t, p
    return None, None


def cache_reliability_rows(run_root, missing):
    """Event-level reliability from the board cache for features without a saved raw table."""
    rows = []
    for path in glob.glob(os.path.join(run_root, "live_board", "cache", "reliability_*.json")):
        for rec in json.load(open(path))["records"]:
            col = rec["participant_column"]
            if col in missing:
                r = float(np.mean([v for v in rec["r"] if v is not None]))
                rows.append({"feature": col, "level": "event", "n": len(rec["participants"]), "r_raw": r,
                             "reliability": 2 * r / (1 + r),
                             "basis": f"A: events, {rec['l_size']} vs {rec['l_size']} (live-board cache)"})
    return rows


def main(run_root=None, resume=False):
    """resume: reuse an existing extension's tables + reliability summary (e.g. after the
    share disconnected) and redo only the correlations and the PCA."""
    run_root = run_root or pc.latest_date_root()
    src = os.path.join(run_root, "analysis_results", "features")
    out = latest_extended_dir(src) if resume else extended_dir(src)
    print(f"Extending {src}\n  -> {out}{' (resume)' if resume else ''}")
    if resume:
        # Everything is written to a LOCAL staging folder first and copied to the share once
        # at the end (rsync, resumable): thousands of small PNG writes straight to the share
        # made it disconnect mid-run twice (2026-12-01). PCA first (small, most wanted).
        import shutil
        import subprocess
        import tempfile
        stage = os.path.join(tempfile.gettempdir(), "extend_feature_run_stage", os.path.basename(out))
        os.makedirs(stage, exist_ok=True)
        for sub in ("csvs", "reliability"):
            shutil.copytree(os.path.join(out, sub), os.path.join(stage, sub), dirs_exist_ok=True)
        print(f"Staging locally in {stage}")
        _, _, df_participants = fp.load_tables(stage)
        rel = fp.load_reliability_summary(stage)
        exclusions = fp.load_heatmap_exclusions()
        feature_pca.run_feature_pca(df_participants, os.path.join(stage, "PCA"), reliability=rel,
                                    exclusions=exclusions,
                                    sel_path=feature_pca.selection_path(os.path.join(run_root, "live_board")))
        fp.run_correlation_heatmaps(df_participants, stage, reliability=rel, exclusions=exclusions)
        for sub in ("PCA", "correlations"):
            subprocess.run(["rsync", "-a", os.path.join(stage, sub) + "/", os.path.join(out, sub) + "/"], check=True)
        print(f"Copied PCA/ and correlations/ to {out}")
        print("Done.")
        return
    df_trials, df_panels, df_participants = fp.load_tables(src)
    df_panels["panel"] = df_panels["panel"].astype(str)
    df_trials["panel"] = df_trials["panel"].astype(str)

    tt_csv, tp_csv = partition_tables(run_root)
    if tp_csv:
        tb = pd.read_csv(tp_csv, dtype={"panel": str})
        df_panels, df_participants = fp.merge_time_budget(df_panels, df_participants, tb)
        print(f"time_Ttrial_* from {tp_csv}")
    saccade_csv = fp.saccade_latency_csv_path(src)
    df_panels, df_participants, _ = fp.add_cv_features(df_panels, df_participants, df_trials, [src],
                                                       time_budget_csvs=(tt_csv, tp_csv), saccade_csv=saccade_csv)
    markov_dir = os.path.join(run_root, "analysis_results", "markov", "wo_exit_enter", "n_transitions", "pca")
    df_participants = df_participants.drop(columns=["Markov_PC1", "Markov_PC2", "Markov_PC3"], errors="ignore")
    df_participants = fp.merge_markov_pca_scores(df_participants, ANNOTATION_METHOD, pca_dir=markov_dir)
    fp.save_tables(df_trials, df_panels, df_participants, out)

    rel = fp.compute_reliability_summary(
        df_trials, df_panels, df_participants, [out, src], fp.reliability_dir(out),
        time_budget_csvs=(tt_csv, tp_csv), saccade_csv=saccade_csv,
        markov_panel_csv=os.path.join(markov_dir, "panel_projection", "panel_projection_scores.csv"))
    missing = {f"{f}_mean" for f in ("pso_duration_ms",)} - set(rel["feature"])
    extra = cache_reliability_rows(run_root, missing)
    if extra:
        rel = pd.concat([rel, pd.DataFrame(extra)], ignore_index=True)
        rel["passes"] = rel["reliability"] >= fp.RELIABILITY_THRESHOLD
        rel["domain"] = rel["feature"].map(lambda f: fp.FEATURE_DOMAIN.get(fp._domain_base_name(f), "grey"))
        rel.to_csv(os.path.join(fp.reliability_dir(out), fp.RELIABILITY_SUMMARY_FILE), index=False)
        fp.plot_reliability_summary(rel, os.path.join(fp.reliability_dir(out), "reliability_summary.png"),
                                    demographics=fp.demographics_text(
                                        df_participants[~df_participants["participant"].isin(fp.EXCLUDED_PARTICIPANTS)]))

    exclusions = fp.load_heatmap_exclusions()
    fp.run_correlation_heatmaps(df_participants, out, reliability=rel, exclusions=exclusions)
    feature_pca.run_feature_pca(df_participants, os.path.join(out, "PCA"), reliability=rel, exclusions=exclusions,
                                sel_path=feature_pca.selection_path(os.path.join(run_root, "live_board")))
    print("Done.")


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    main(args[0] if args else None, resume="--resume" in sys.argv)
