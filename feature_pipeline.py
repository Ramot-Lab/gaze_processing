import os
import re
from datetime import date as date_cls
from itertools import combinations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import statsmodels.api as sm
from scipy.stats import pearsonr, linregress, ttest_ind
from scipy.spatial import ConvexHull
from scipy.spatial.distance import squareform
from scipy.cluster.hierarchy import linkage, optimal_leaf_ordering, leaves_list
from statsmodels.stats.multitest import multipletests
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Patch
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from participant_gaze_data_manager import ParticipantGazeDataManager
from trial_manager import TrialManager
from constants import KEY_CALIBRATION_INFO
import pipeline_config
import saccade_latency_analysis


# ============================================================
# CONFIG
# ============================================================
NOAM_DATA_PATH = "/Volumes/ramot/Noam_M/Results/Behavior"
SCORES_CSV = "/Volumes/ramot/Noam_M/preliminary_results/behavior_scores/all_scores.csv"
# Saccade latency (decision 2026-11-05): no longer read from the external
# .../saccade_latency/Maysan_test/compiled_latencies.csv (I-DT @ 100 Hz) - main() computes
# it per run via saccade_latency_analysis.main (gazeNET @ 600 Hz on fxsp) into
# <run_dir>/saccade_latency/compiled_latencies.csv. Always model-based, whatever this
# run's annotation_method, since fxsp has no threshold-based Stage 1 output.
IDO_TABLE_XLSX = pipeline_config.BEHAVIORAL_SUMMARY_XLSX  # decision 2026-11-12: the current summary table
# Legacy fallback only - main() resolves the real, per-method output dir via
# pipeline_config.feature_output_dir(annotation_method).
OUTPUT_BASE_DIR = "/Volumes/ramot/Noam_M/preliminary_results/all_features/"

EXCLUDED_PARTICIPANTS = ['PT914', 'LY082', 'KH736']
PANELS = ["0", "i1", "l4", "a3", "a5", "l3"]

TRIAL_FEATURE_ATTRS = [
    "dispersions_global_bcea",
    "dispersions_global_rms",
    "fixation_counts_per_trial",
    "symbol_counts_per_trial",
    "trial_in_search_durations_ms",
    "time_in_relevant_fixations_ms",
    "num_of_searches_per_trial",
    "unique_counts_per_trial",
    "revisits_per_trial",
    "search_distance_per_trial",
]

MIN_TRIALS_RELIABILITY = 150   # internal to trial-level reliability split-half
MIN_PANELS_RELIABILITY = 4     # internal to panel-level reliability split-half
# Participant-level rule (decision Noam 2026-11-29), applied to EACH feature separately:
# a panel counts for a feature only if that feature has a value there after its own
# exclusions (preprocessing exclusions remove a panel for every feature; a feature-specific
# exclusion only blanks that feature). The participant value is the mean of panel means
# over those panels, and is NaN for that feature alone if fewer than this many remain.
# Every such feature gets a <base>_n_panels column (not a feature - see
# _select_feature_columns). Not applied to: score (mean over all valid panels),
# saccade latency (separate non-SDMT task), calibration (data-quality covariate),
# Markov PCs (Markov's own >= 4 panel rule).
MIN_PANELS_PER_FEATURE = 2
N_PANELS_SUFFIX = "_n_panels"
# SDMT time budget (decision Noam 2026-11-29, sdmt_decomposition/gaze_time_partition.py):
# per-trial time in each part of the gaze-anchored partition, = panel sum / number of
# targets inside the analysed windows (the "Ttrial" version - per trial, like every other
# trial feature, never divided by the score). Panel-level columns; participant level adds
# _mean/_std. A panel with > MISSED_TARGET_PCT_LIMIT % of its targets never fixated is
# blanked for these features only.
TIME_BUDGET_PARTS = ["encode_pre", "encode_recheck", "encode_post", "search", "rest"]
TIME_BUDGET_FEATURES = [f"time_Ttrial_{p}" for p in TIME_BUDGET_PARTS] + ["time_Ttrial_window"]
# Saccade-latency trial counts (compiled_latencies.csv) are far lower than in-task
# trials/panels - 60 gives a 30-value-per-half split (max_l = min_count // 2), a better
# inclusion/data-richness trade-off than reusing MIN_TRIALS_RELIABILITY (150, above this
# data's own max). Originally set on the old I-DT table (range ~7-97, 87/92 kept); on the
# gazeNET 600 Hz table (2026-11-04: range 59-99, median 91) it keeps 115/116.
MIN_SACCADE_LATENCY_RELIABILITY = 60
MIN_FIXATION_BCEA_RELIABILITY = 60
MIN_PSO_DURATION_RELIABILITY = 60
RELIABILITY_REPETITIONS = 1000
# Reliability summary (decision Noam 2026-12-01): one Spearman-Brown-corrected split-half
# value per participant-level feature, used to filter the reduced correlation heatmaps and
# the feature PCA. Method by the feature's own unit:
#   trial-level / per-event features -> the pipeline's own trial/event split (A):
#       MIN_TRIALS_RELIABILITY trials or MIN_*_RELIABILITY events, L = min_count // 2 per half
#   panel-level-only features        -> panel split (B): 3 vs 3 panels (participants with
#       all 6 panels), 2 vs 2 when fewer than 10 participants qualify - as in Phase B
#       (sdmt_decomposition/phase_b_features.reliability)
# Spearman-Brown: r_sb = 2r / (1 + r) (Spearman 1910; Brown 1910).
RELIABILITY_THRESHOLD = 0.75
RELIABILITY_SUMMARY_FILE = "reliability_summary.csv"
# Coefficient of variation features (decision Noam 2026-12-01): SD / mean of a feature's
# single values (trials or events) WITHIN one panel, then the mean over the participant's
# panels (>= MIN_PANELS_PER_FEATURE). Consistency independent of the level, since SD
# scales with the mean for durations (MacDonald, Nyberg & Baeckman 2006). Columns are
# <base>_cv at panel and participant level. A feature whose per-trial values are 0 in more
# than CV_MAX_ZERO_FRACTION of all trials gets no CV (a mean near 0 makes SD/mean unstable).
CV_SUFFIX = "_cv"
CV_MAX_ZERO_FRACTION = 0.5
CV_MIN_VALUES_PER_PANEL = 3
CV_TRIAL_FEATURES = ["fixation_counts_per_trial", "symbol_counts_per_trial", "trial_in_search_durations_ms",
                     "time_in_relevant_fixations_ms", "search_distance_per_trial", "num_of_searches_per_trial",
                     "dispersions_global_bcea", "revisits_per_trial"]  # revisits: dropped by the zero rule
# time budget per trial window: value per item = part / n_targets_in_window
CV_TIME_BUDGET_PARTS = ["encode_pre", "encode_recheck", "encode_post", "search", "rest", "window"]
# Markov PCs used as features (decision Noam 2026-12-01): digits only (no ENTER/EXIT),
# normalized by number of transitions - live_board_cache.MARKOV_VARIANTS key.
MARKOV_FEATURE_VARIANT = "wo_n_transitions"
TYPICALITY_COVERAGE_PCTL = 20  # keep participants above this percentile of total trials (~top 80%)
TYPICALITY_SLOPE_COVERAGE_PCT = 80  # % of a panel's own participants that must have reached a trial_idx
                                     # for it to count toward typicality_slope's "last 10" window
SYMBOL_CORR_SCORE_SD_CUTOFF = 2.0  # #symbols_corr_to_mean: keep participants within +-2 SD of a panel's own mean score
MIN_TRIALS_FOR_SYMBOL_CORR = 5  # minimum matched trial_idx positions required to compute a participant's own r

ID_COLS_TRIAL = {"participant", "panel", "trial_idx"}
ID_COLS_PANEL = {"participant", "panel"}
ID_COLS_PARTICIPANT = {"participant", "group", "Gender"}

PARTIAL_CORR_COVARIATES = {
    "dispersions_global_bcea_mean": "Global Dispersion (BCEA)",
    "fixation_counts_per_trial_mean": "Fixation Count",
    "symbol_counts_per_trial_mean": "Symbol Count",
    "trial_in_search_durations_ms_mean": "Search Duration (ms)",
    "time_in_relevant_fixations_ms_mean": "Time in Relevant Fixations (ms)",
    "num_of_searches_per_trial_mean": "Number of Searches",
    "search_distance_per_trial_mean": "Search Distance (Dictionary)",
}

CORRELATION_SUBSETS = {
    "all": lambda df: pd.Series(True, index=df.index),
    "MS": lambda df: df["group"].isin(["MS", "pwMS"]),
    "HC": lambda df: df["group"] == "HC",
}


# Standing rule (2026-09-27): every population-level plot in this pipeline shows N, the
# HC/pwMS split, and the F/M split of whoever's actually behind it - mirrors
# markov_analyzer.py's MarkovAnalyzer._build_demographics_text/_annotate_demographics.
def demographics_text(df_participants):
    """df_participants: any dataframe with 'group' and/or 'Gender' columns (a full
    participant table, or an already-filtered subset - the text always describes exactly
    the rows passed in, so callers should filter first)."""
    n = len(df_participants)
    if "group" in df_participants.columns:
        n_hc = int((df_participants["group"] == "HC").sum())
        n_ms = int(df_participants["group"].isin(["MS", "pwMS"]).sum())
    else:
        n_hc = n_ms = 0
    if "Gender" in df_participants.columns:
        g = df_participants["Gender"].astype(str).str.strip().str.upper().str[:1]
        n_f = int((g == "F").sum())
        n_m = int((g == "M").sum())
    else:
        n_f = n_m = 0
    n_unknown = n - n_f - n_m
    text = f"N={n} (HC={n_hc}, pwMS={n_ms})\nSex: F={n_f}, M={n_m}"
    if n_unknown > 0:
        text += f", unknown={n_unknown}"
    return text


def annotate_demographics(text, ax=None, loc="lower left", on_figure=False):
    """Draws `text` (from demographics_text) as a small box on the given/current axes,
    or in a figure-level corner (on_figure=True) when the axes are already full of real
    content (e.g. a heatmap). No-op if text is falsy, so callers can pass None freely."""
    if not text:
        return
    xy = (0.01, 0.01) if "lower" in loc else (0.01, 0.99)
    va = "bottom" if "lower" in loc else "top"
    target = plt.gcf() if on_figure else (ax or plt.gca())
    transform = plt.gcf().transFigure if on_figure else target.transAxes
    target.text(xy[0], xy[1], text, transform=transform, fontsize=9,
                 verticalalignment=va, bbox=dict(facecolor='white', alpha=0.75, edgecolor='gray'))

# "compute" rebuilds everything fresh (reading Stage 1's saved annotated CSVs where
# available - see build_trial_managers); "load" reads previously-saved tables instead.
# Defaults to "compute" - always freshly calculated, per instruction; "load" is kept for
# ad hoc reuse of a specific prior run but is no longer the default.
MODE = "compute"
LOAD_DATE = None  # e.g. "2026_07_12"; None -> most recent available run

RUN_RELIABILITY = True
RUN_CORRELATIONS = True
RUN_GROUP_COMPARISON = True
RUN_PCA = True
RUN_PARTIAL_CORR = False  # off (decision 2026-11-12) - new logic to be defined
RUN_KEY_ENTRY_STRATEGY = True
RUN_SYMBOL_COUNT_STABILITY = True


# ============================================================
# 0. OUTPUT LAYOUT (decision 2026-11-12)
# ============================================================
# run_dir is the features folder (<date>/analysis_results/features in a full run):
#   csvs/                 trial/panel/participant_features.csv, exclusion_log.csv,
#                         event_durations.csv (raw fixation/saccade durations)
#   non_SDMT/             saccade_latency/ (copied fxsp table), fixation_bcea/
#                         (per-fixation table), demographics/ (copy of the summary xlsx)
#   reliability/          trial_level/, panel_level/, per_event/<feature>/
#   group_t_tests/        stats.csv, ranked grids, boxplots/
#   correlations/<all|MS|HC>/<reduced|full>/   heatmap_by_<domain|source|cluster>.png,
#                         correlation_values.csv, scatterplots/
#   PCA/
# key_entry_strategy/ and symbol_count_over_panels/ are siblings of run_dir.
def tables_dir(run_dir):
    return os.path.join(run_dir, "csvs")


def non_sdmt_dir(run_dir, name):
    return os.path.join(run_dir, "non_SDMT", name)


def sibling_analysis_dir(run_dir, name):
    """<analysis_results>/<name> - analyses that sit next to features/, not inside it."""
    return os.path.join(os.path.dirname(os.path.normpath(run_dir)), name)


def group_t_tests_dir(run_dir):
    return os.path.join(run_dir, "group_t_tests")


# ============================================================
# 1. PARTICIPANT DISCOVERY
# ============================================================
class Participant:
    def __init__(self, name, group):
        self.name = name
        self.group = group
        self.scores = {}
        self.trial_managers = {}

    def add_score(self, panel_name, score):
        self.scores[panel_name] = score


def discover_participants(data_path=NOAM_DATA_PATH):
    participants_dict = {"HC": [], "pwMS": []}
    for group in participants_dict:
        group_path = os.path.join(data_path, group)
        if not os.path.isdir(group_path):
            continue
        for p_name in os.listdir(group_path):
            if p_name == "NN111":
                continue
            if os.path.isdir(os.path.join(group_path, p_name, "SDMT")):
                participants_dict[group].append(p_name)
    return participants_dict


def extract_scores_table(participants_dict, data_path=NOAM_DATA_PATH, panels=PANELS):
    """Extracts SDMT scores directly from each participant's SDMT/*.wav filenames
    (img_test_<PANEL>_strikes_<SCORE>.wav) - the original source of truth, not a
    cached/master CSV (decision 2026-09-27, prompted by investigating a missing
    YP095/panel-0 score: SCORES_CSV was found to be completely empty on disk, meaning
    load_scores() had been silently depending entirely on its own inline WAV-fallback
    for every single participant - this makes that extraction an explicit, saved,
    auditable step instead of an invisible fallback). One row per participant x panel
    (NaN score if that panel's WAV file is missing/unparseable) - same shape as
    markov_loader.py's DataManager.save_score_summary_table, but written to
    feature_pipeline's own SCORES_CSV location."""
    records = []
    for group, names in participants_dict.items():
        for p_name in names:
            sdmt_path = os.path.join(data_path, group, p_name, "SDMT")
            panel_scores = {}
            if os.path.exists(sdmt_path):
                for f in os.listdir(sdmt_path):
                    if f.endswith(".wav"):
                        pm = re.search(r"img_test_(.+?)_strikes", f)
                        sm = re.search(r"_strikes_(\d+)", f)
                        if pm and sm:
                            panel_scores[pm.group(1).strip().lower()] = int(sm.group(1))
            for panel in panels:
                records.append({"Group": group, "Participant": p_name, "Panel": panel,
                                 "SDMT_Score": panel_scores.get(panel, np.nan)})
    return pd.DataFrame(records)


def save_scores_table(participants_dict, out_path=SCORES_CSV, data_path=NOAM_DATA_PATH):
    df = extract_scores_table(participants_dict, data_path=data_path)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    df.to_csv(out_path, index=False)
    n_nonnull = int(df["SDMT_Score"].notna().sum())
    print(f"Saved scores table: {len(df)} rows ({n_nonnull} with a real score) -> {out_path}")
    return df


def load_scores(participants_dict, scores_csv=SCORES_CSV, data_path=NOAM_DATA_PATH):
    try:
        scores_df = pd.read_csv(scores_csv)
    except Exception as e:
        print(f"Warning: could not load scores CSV: {e}")
        scores_df = pd.DataFrame()

    participants = []
    for group, names in participants_dict.items():
        for p_name in names:
            p_obj = Participant(p_name, group)
            scores_found = False

            if not scores_df.empty:
                p_scores = scores_df[(scores_df["Group"] == group) & (scores_df["Participant"] == p_name)]
                if not p_scores.empty:
                    for _, row in p_scores.iterrows():
                        panel_name = str(row["Panel"]).strip().lower()
                        p_obj.add_score(panel_name, row["SDMT_Score"])
                    scores_found = True

            if not scores_found:
                sdmt_path = os.path.join(data_path, group, p_name, "SDMT")
                if os.path.exists(sdmt_path):
                    for f in os.listdir(sdmt_path):
                        if f.endswith(".wav"):
                            pm = re.search(r"img_test_(.+?)_strikes", f)
                            sm = re.search(r"_strikes_(\d+)", f)
                            if pm and sm:
                                p_obj.add_score(pm.group(1).strip().lower(), int(sm.group(1)))

            participants.append(p_obj)

    print(f"Loaded {len(participants)} participants.")
    return participants


# ============================================================
# 2. BUILD TRIAL MANAGERS (compute mode only)
# ============================================================
def build_trial_managers(participants, data_path=NOAM_DATA_PATH, annotation_method="threshold_based", date_str=None):
    """
    Loads the gaze+evt data for each panel from Stage 1's saved annotated CSV
    (pipeline_config.load_annotated_csv) for annotation_method - NEVER re-runs
    annotate_gaze_events live (decision 2026-09-27: Stage 2/3 only ever reads Stage 1's
    saved output). A panel with no Stage 1 CSV and no logged exclusion reason is just
    skipped (logged as its own exclusion reason), not recomputed on demand.
    ParticipantGazeDataManager is still constructed either way - TrialManager needs it
    for message/press timing and the panel image, neither of which is part of the
    saved CSV.

    Returns (valid_participants, exclusions) - exclusions is a list of
    {participant, group, panel, reason} dicts, same shape as markov_loader.py's, so both
    stages' drops are directly comparable in the final report.
    """
    valid_participants = []
    exclusions = []
    for participant in participants:
        participant.trial_managers = {}
        has_any_data = False
        try:
            # Full path, not bare participant.name - required for sd.group/self.name to
            # come out right inside ParticipantGazeDataManager.
            subject_dir = os.path.join(data_path, participant.group, participant.name)
            participant_data = ParticipantGazeDataManager(subject_dir, data_path, "SDMT", participant.group)
            for panel in participant.scores.keys():
                try:
                    stage1_reason = None
                    try:
                        # corrected=True (decision 2026-09-22): feature analysis's
                        # TrialManager construction goes through the same y-value-dependent
                        # Search/Sequence building as Markov analysis, so it also reads the
                        # whole-dictionary-drift-corrected gaze, not raw.
                        annotated_data = pipeline_config.load_annotated_csv(
                            annotation_method, participant.group, participant.name, panel,
                            date_str=date_str, corrected=True)
                    except FileNotFoundError:
                        stage1_reason = pipeline_config.stage1_exclusion_reason(
                            annotation_method, participant.name, panel, date_str=date_str)
                        if stage1_reason is not None:
                            raise FileNotFoundError(f"preprocessing_exclusion: {stage1_reason}")
                        # Decision 2026-09-27: live re-annotation is disabled here by
                        # policy - Stage 2/3 only ever reads Stage 1's saved output, so
                        # a genuinely missing (not excluded) CSV is just skipped, not
                        # recomputed on demand.
                        raise FileNotFoundError(
                            f"no Stage 1 annotated CSV found for {participant.name}/{panel}/"
                            f"{annotation_method} and no exclusion reason logged - live "
                            f"re-annotation is disabled here by policy")
                    participant.trial_managers[panel] = TrialManager(
                        participant_data, panel, annotated_data=annotated_data,
                        annotation_method=annotation_method)
                    # Which samples were interpolated (Stage 1, decision 2026-11-10), for
                    # the BCEA interpolation rules in _collect_fixation_bcea_records; None
                    # for Stage 1 folders saved before the mask existed.
                    participant.trial_managers[panel].interpolated_t = pipeline_config.load_interpolated_t(
                        annotation_method, participant.group, participant.name, panel, date_str=date_str)
                    # For the calibration_accuracy_deg/calibration_std features (decision
                    # 2026-11-29) - same per-event Data Quality parse already used for the
                    # accuracy exclusion gate, just not thresholded here.
                    participant.trial_managers[panel].calibration_info = participant_data.matched_data[panel].get(
                        KEY_CALIBRATION_INFO)
                    # Real recording length in us (last - first sample, = the raw Tobii panel
                    # length), for the time-budget partition (decision 2026-11-29).
                    participant.trial_managers[panel].panel_length_us = float(
                        annotated_data["t"].max() - annotated_data["t"].min())
                    has_any_data = True
                except Exception as e:
                    print(f"  Error loading {participant.name} - {panel}: {e}")
                    reason = f"preprocessing_exclusion: {stage1_reason}" if stage1_reason is not None else f"{type(e).__name__}: {e}"
                    exclusions.append({"participant": participant.name, "group": participant.group,
                                        "panel": panel, "reason": reason})
        except Exception as e:
            print(f"Could not load data manager for {participant.name}: {e}")
            exclusions.append({"participant": participant.name, "group": participant.group,
                                "panel": None, "reason": f"participant_load_error: {type(e).__name__}: {e}"})

        if has_any_data:
            valid_participants.append(participant)
        else:
            print(f"Removing {participant.name} (no valid data found for any panel)")

    print(f"Final number of participants with valid data: {len(valid_participants)}")
    return valid_participants, exclusions


def save_exclusion_log(exclusions, run_dir):
    os.makedirs(tables_dir(run_dir), exist_ok=True)
    out_path = os.path.join(tables_dir(run_dir), "exclusion_log.csv")
    pd.DataFrame(exclusions).to_csv(out_path, index=False)
    print(f"Saved {len(exclusions)} exclusion rows to {out_path}")


def participant_from_panels(panel_df, value_col, out_mean, out_std=None, std_from=None, n_col=None,
                            min_panels=MIN_PANELS_PER_FEATURE):
    """Participant-level value of ONE feature from its panel-level values (decision Noam
    2026-11-29). Only panels where value_col is not NaN count (so one feature's own
    exclusions never remove a panel from another feature). out_mean = mean over those
    panels; out_std = SD across them, or - when std_from is given - the mean over the same
    panels of that within-panel SD column (keeps the meaning of a per-trial feature's
    _std: trial-to-trial variability). Both are NaN when fewer than min_panels panels
    count. n_col (default <out_mean without _mean>_n_panels) = number of panels that
    counted. Returns one row per participant present in panel_df."""
    base = out_mean[:-len("_mean")] if out_mean.endswith("_mean") else out_mean
    n_col = n_col or f"{base}{N_PANELS_SUFFIX}"
    valid = panel_df[panel_df[value_col].notna()]
    g = valid.groupby("participant")
    out = pd.DataFrame({"participant": panel_df["participant"].unique()}).set_index("participant")
    out[n_col] = g[value_col].size()
    out[n_col] = out[n_col].fillna(0).astype(int)
    enough = out[n_col] >= min_panels
    out[out_mean] = g[value_col].mean().where(enough)
    if out_std is not None:
        std = g[std_from].mean() if std_from is not None else g[value_col].std()
        out[out_std] = std.where(enough)
    return out.reset_index()


# ============================================================
# 3. CORE TRIAL / PANEL TABLES
# ============================================================
def extract_trial_table(participants):
    rows = []
    for participant in participants:
        for panel, tm in participant.trial_managers.items():
            feature_dicts = {attr: getattr(tm.features, attr, {}) for attr in TRIAL_FEATURE_ATTRS}
            trial_indices = set()
            for d in feature_dicts.values():
                trial_indices.update(d.keys())

            for t_idx in sorted(trial_indices):
                row = {"participant": participant.name, "panel": panel, "trial_idx": t_idx}
                for attr in TRIAL_FEATURE_ATTRS:
                    row[attr] = feature_dicts[attr].get(t_idx, np.nan)
                rows.append(row)

    return pd.DataFrame(rows)


def build_panel_table(df_trials, participants):
    scores_lookup = {(p.name, panel): score for p in participants for panel, score in p.scores.items()}

    stats = df_trials.groupby(["participant", "panel"])[TRIAL_FEATURE_ATTRS].agg(["mean", "std"])
    stats.columns = [f"{col}_{stat}" for col, stat in stats.columns]
    stats = stats.reset_index()
    stats["score"] = stats.apply(lambda r: scores_lookup.get((r["participant"], r["panel"]), np.nan), axis=1)

    # percent_{n}_unique_symbols_in_trial bins, derived straight from unique_counts_per_trial
    percent_rows = []
    for (participant, panel), group in df_trials.groupby(["participant", "panel"]):
        counts = group["unique_counts_per_trial"].dropna()
        total = len(counts)
        row = {"participant": participant, "panel": panel}
        # Only 0 and 1 unique symbols kept (decision 2026-09-27) - percent_2..percent_9
        # were noise, not analyzed.
        for n in (0, 1):
            row[f"percent_{n}_unique_symbols_in_trial"] = (counts == n).sum() / total * 100 if total else np.nan
        percent_rows.append(row)

    df_panels = stats.merge(pd.DataFrame(percent_rows), on=["participant", "panel"], how="left")
    return df_panels


def compute_panel_slopes(df_trials, df_panels):
    def _slope(group):
        group = group.sort_values("trial_idx").dropna(subset=["symbol_counts_per_trial"])
        if len(group) < 10:
            return np.nan
        subset = pd.concat([group.head(5), group.tail(5)])
        slope, *_ = linregress(subset["trial_idx"], subset["symbol_counts_per_trial"])
        return slope

    slopes = (
        df_trials.groupby(["participant", "panel"])
        .apply(_slope, include_groups=False)
        .reset_index(name="first5_last5_slope")
    )
    return df_panels.merge(slopes, on=["participant", "panel"], how="left")


def compute_typicality(df_trials, coverage_pctl=TYPICALITY_COVERAGE_PCTL):
    total_trials_per_participant = df_trials.groupby("participant").size()
    cutoff = np.percentile(total_trials_per_participant.values, coverage_pctl)
    eligible_participants = set(total_trials_per_participant[total_trials_per_participant > cutoff].index)

    eligible_trials = df_trials[df_trials["participant"].isin(eligible_participants)]
    trial_means = (
        eligible_trials.groupby(["panel", "trial_idx"])["symbol_counts_per_trial"]
        .mean()
        .rename("trial_mean")
        .reset_index()
    )

    df_trials = df_trials.merge(trial_means, on=["panel", "trial_idx"], how="left")
    df_trials["typicality"] = np.where(
        df_trials["participant"].isin(eligible_participants),
        df_trials["symbol_counts_per_trial"] - df_trials["trial_mean"],
        np.nan,
    )
    # typicality_abs (decision 2026-11-15): |typicality| - undirected "how far from the
    # population's pace" instead of typicality's own signed "above/below the population's
    # pace" - same eligibility/trial_mean, just the magnitude.
    df_trials["typicality_abs"] = df_trials["typicality"].abs()
    df_trials = df_trials.drop(columns=["trial_mean"])

    print(f"Typicality: {len(eligible_participants)}/{df_trials['participant'].nunique()} participants "
          f"above the {coverage_pctl}th percentile cutoff ({cutoff:.1f} total trials).")
    return df_trials


def compute_typicality_slope(df_trials, df_panels, coverage_pct=TYPICALITY_SLOPE_COVERAGE_PCT,
                              value_col="typicality", out_col=None):
    """typicality_slope - panel-level feature (decision 2026-11-12). Unlike
    first5_last5_slope (each participant's own first-5/last-5 trials, by their own
    trial count), this uses a FIXED trial_idx window that is the SAME for every
    participant in a given panel: trial_idx 0-9 ('first 10') vs. the last 10 trial_idx
    positions that at least `coverage_pct`% of the panel's OWN participants actually
    reached ('last 10') - found once per panel from the whole population's per-trial-
    position coverage curve, not per participant. Requires df_trials[value_col] to
    already be populated (compute_typicality must run first).

    slope = (mean value over the last-10 window - mean value over the first-10 window)
    / (mean trial_idx of the last-10 window actually used - mean trial_idx of the
    first-10 window actually used) - a two-point slope in real value-per-trial units,
    matching first5_last5_slope's own units convention. NaN if a participant has no
    valid value in either window, or if a panel's last-10 window would overlap the
    first-10 window (too few trials overall to form two separate blocks).

    value_col/out_col (decision 2026-11-15): same mechanism reused for typicality_abs_slope
    (value_col="typicality_abs") - out_col defaults to f"{value_col}_slope" (so
    "typicality" -> "typicality_slope", "typicality_abs" -> "typicality_abs_slope")."""
    out_col = out_col or f"{value_col}_slope"
    rows = []
    for panel, panel_trials in df_trials.groupby("panel"):
        n_participants = panel_trials["participant"].nunique()
        coverage = panel_trials.groupby("trial_idx")["participant"].nunique() / n_participants * 100
        eligible_trial_idx = coverage[coverage >= coverage_pct].index
        if len(eligible_trial_idx) == 0:
            print(f"{out_col}: panel {panel} has no trial_idx reached by >= {coverage_pct}% "
                  f"of its participants - skipped.")
            continue
        last_trial_idx = eligible_trial_idx.max()
        if last_trial_idx - 9 < 10:
            print(f"{out_col}: panel {panel}'s last-10 window (ending at trial_idx "
                  f"{last_trial_idx}) would overlap the first-10 window - skipped.")
            continue
        first10_idx = set(range(0, 10))
        last10_idx = set(range(last_trial_idx - 9, last_trial_idx + 1))

        for participant, g in panel_trials.groupby("participant"):
            g = g.dropna(subset=[value_col])
            first_vals = g.loc[g["trial_idx"].isin(first10_idx), ["trial_idx", value_col]]
            last_vals = g.loc[g["trial_idx"].isin(last10_idx), ["trial_idx", value_col]]
            if first_vals.empty or last_vals.empty:
                rows.append({"participant": participant, "panel": panel, out_col: np.nan})
                continue
            x_first, x_last = first_vals["trial_idx"].mean(), last_vals["trial_idx"].mean()
            slope = (last_vals[value_col].mean() - first_vals[value_col].mean()) / (x_last - x_first)
            rows.append({"participant": participant, "panel": panel, out_col: slope})

    slopes = pd.DataFrame(rows)
    return df_panels.merge(slopes, on=["participant", "panel"], how="left")


def compute_symbols_corr_to_mean(df_trials, df_panels, sd_cutoff=SYMBOL_CORR_SCORE_SD_CUTOFF,
                                   min_trials=MIN_TRIALS_FOR_SYMBOL_CORR):
    """#symbols_corr_to_mean (decision 2026-11-08) - deliberately NOT named/treated as a
    replacement for 'typicality': typicality is a per-trial LEVEL deviation (participant's
    symbol count minus the population's at the same trial position); this is a SHAPE
    measure instead - does this participant's own trial-to-trial rise-and-fall in
    symbol_counts_per_trial correlate with the population's, independent of their overall
    level. Computed per panel: participants whose panel score falls within sd_cutoff SD of
    that panel's own mean score define (and receive) the measure - score-outlier
    participants on a panel get NaN there, excluded from both sides. Among score-eligible
    participants, the population-mean vector is each trial_idx's mean symbol_counts_per_trial
    across them; each eligible participant's own vector (their own trial_idx values) is
    Pearson-correlated against it, matched on trial_idx. Needs >= min_trials matched points
    and nonzero variance on both sides - otherwise NaN. (Zero variance happens when a
    participant's own symbol count is identical on every one of their trials - a flat
    performer - which makes Pearson's std-based denominator zero and the correlation
    mathematically undefined, the same failure mode already seen elsewhere in this
    pipeline's BCEA correlation term, independent of the score-based exclusion above.)"""
    rows = []
    for panel, panel_scores in df_panels.groupby("panel"):
        s_mean, s_std = panel_scores["score"].mean(), panel_scores["score"].std()
        if pd.isna(s_std) or s_std == 0:
            eligible = set(panel_scores["participant"])
        else:
            lo, hi = s_mean - sd_cutoff * s_std, s_mean + sd_cutoff * s_std
            eligible = set(panel_scores.loc[panel_scores["score"].between(lo, hi), "participant"])

        panel_trials = df_trials[(df_trials["panel"] == panel) & (df_trials["participant"].isin(eligible))]
        trial_mean = panel_trials.groupby("trial_idx")["symbol_counts_per_trial"].mean()

        for participant, g in panel_trials.groupby("participant"):
            own = g.set_index("trial_idx")["symbol_counts_per_trial"].rename("own")
            matched = pd.concat([own, trial_mean.rename("pop_mean")], axis=1, join="inner").dropna()
            if len(matched) < min_trials or matched["own"].std() == 0 or matched["pop_mean"].std() == 0:
                r = np.nan
            else:
                r, _ = pearsonr(matched["own"], matched["pop_mean"])
            rows.append({"participant": participant, "panel": panel, "symbols_corr_to_mean": r})

        for participant in set(panel_scores["participant"]) - eligible:
            rows.append({"participant": participant, "panel": panel, "symbols_corr_to_mean": np.nan})

    return pd.DataFrame(rows)


def merge_symbols_corr_to_mean(df_trials, df_panels, df_participants,
                                 sd_cutoff=SYMBOL_CORR_SCORE_SD_CUTOFF, min_trials=MIN_TRIALS_FOR_SYMBOL_CORR):
    """Panel- and participant-level #symbols_corr_to_mean in one pass, mean-of-panel-means
    at participant level (decision 2026-09-29's convention, applied here too)."""
    corr_df = compute_symbols_corr_to_mean(df_trials, df_panels, sd_cutoff=sd_cutoff, min_trials=min_trials)
    df_panels = df_panels.merge(corr_df, on=["participant", "panel"], how="left")

    # >= MIN_PANELS_PER_FEATURE panels with a value (score-outlier panels are blank for this
    # feature only) + symbols_corr_to_mean_n_panels (decision 2026-11-29)
    participant_stats = participant_from_panels(corr_df, "symbols_corr_to_mean", "symbols_corr_to_mean_mean",
                                                "symbols_corr_to_mean_std")
    df_participants = df_participants.merge(participant_stats, on="participant", how="left")

    n_valid = corr_df["symbols_corr_to_mean"].notna().sum()
    print(f"#symbols_corr_to_mean: {n_valid}/{len(corr_df)} participant x panel rows have a value "
          f"(the rest excluded by the +-{sd_cutoff} SD panel-score cutoff, or too few/constant trials).")
    return df_panels, df_participants


def plot_symbols_corr_to_mean_examples(df_trials, df_panels, panel, out_path, demographics=None):
    """Picks the lowest-, median-, and highest-correlation score-eligible participants on
    `panel` and overlays each one's own symbol_counts_per_trial trajectory against the
    population-mean trajectory it was correlated against - the clearest way to see what a
    high vs. low #symbols_corr_to_mean value actually looks like, rather than just reading
    the number."""
    panel_rows = df_panels[(df_panels["panel"] == panel) & df_panels["symbols_corr_to_mean"].notna()]
    if len(panel_rows) < 3:
        print(f"Skipping example-trajectory plot for panel {panel}: only {len(panel_rows)} eligible participants.")
        return

    sorted_rows = panel_rows.sort_values("symbols_corr_to_mean")
    picks = {
        "Lowest r": sorted_rows.iloc[0],
        "Median r": sorted_rows.iloc[len(sorted_rows) // 2],
        "Highest r": sorted_rows.iloc[-1],
    }

    eligible = set(panel_rows["participant"])
    panel_trials = df_trials[(df_trials["panel"] == panel) & (df_trials["participant"].isin(eligible))]
    trial_mean = panel_trials.groupby("trial_idx")["symbol_counts_per_trial"].mean()

    fig, axes = plt.subplots(1, 3, figsize=(16, 5), sharey=True)
    for ax, (label, row) in zip(axes, picks.items()):
        p = row["participant"]
        own = (df_trials[(df_trials["panel"] == panel) & (df_trials["participant"] == p)]
               .set_index("trial_idx")["symbol_counts_per_trial"].sort_index())
        ax.plot(trial_mean.index, trial_mean.values, "k--", linewidth=2, label="Population mean (eligible)")
        ax.plot(own.index, own.values, "o-", color="teal", alpha=0.85, label=p)
        ax.set_title(f"{label}: {p}\nr={row['symbols_corr_to_mean']:.3f}")
        ax.set_xlabel("trial_idx")
        ax.legend(fontsize=8)
    axes[0].set_ylabel("symbol_counts_per_trial")
    plt.suptitle(f"#symbols_corr_to_mean - example trajectories (panel {panel})", fontsize=14, fontweight="bold")
    annotate_demographics(demographics, on_figure=True)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Example-trajectory plot saved: panel {panel} -> {out_path}")


def run_symbols_corr_to_mean_diagnostics(df_trials, df_panels, df_participants, run_dir,
                                           excluded=EXCLUDED_PARTICIPANTS):
    """Interpretive output for #symbols_corr_to_mean (decision 2026-11-08): an example-
    trajectory plot (what a high/low r actually looks like), a population distribution,
    and the standard MS-vs-HC boxplot+Welch's-t-test used for every other signal feature."""
    out_dir = os.path.join(run_dir, "symbols_corr_to_mean")
    os.makedirs(out_dir, exist_ok=True)

    valid_counts = df_panels[df_panels["symbols_corr_to_mean"].notna()].groupby("panel").size()
    if valid_counts.empty:
        print("No panel has any valid #symbols_corr_to_mean values - skipping diagnostics.")
        return

    df = df_participants[~df_participants["participant"].isin(excluded)]
    demographics = demographics_text(df)

    plot_symbols_corr_to_mean_examples(df_trials, df_panels, valid_counts.idxmax(),
                                        os.path.join(out_dir, f"example_trajectories_panel_{valid_counts.idxmax()}.png"),
                                        demographics=demographics)

    plt.figure(figsize=(8, 6))
    plt.hist(df["symbols_corr_to_mean_mean"].dropna(), bins=20, color="teal", edgecolor="black", alpha=0.8)
    plt.xlabel("#symbols_corr_to_mean (participant-level mean)")
    plt.ylabel("Count")
    plt.title("Distribution of #symbols_corr_to_mean across participants")
    annotate_demographics(demographics)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "distribution.png"), dpi=150, bbox_inches="tight")
    plt.close()

    plot_group_boxplot_with_ttest(df, "symbols_corr_to_mean_mean", "#symbols_corr_to_mean",
                                   os.path.join(out_dir, "group_comparison.png"), demographics=demographics)

    print(f"#symbols_corr_to_mean diagnostics saved to {out_dir}")


# ============================================================
# 3b. KEY-ENTRY STRATEGY (decision 2026-11-11: wired in from key_entry_strategy.py)
# ============================================================
def key_entry_dir(run_dir):
    return sibling_analysis_dir(run_dir, "key_entry_strategy")


def key_entry_trial_table_path(run_dir):
    return os.path.join(key_entry_dir(run_dir), "keyent_trial_table.csv")


def build_and_save_key_entry_table(participants, run_dir):
    """Compute mode only (needs the built TrialManagers): one row per trial, saved
    before anything is derived from it, like the per-fixation BCEA table."""
    import key_entry_strategy as kes
    df_keyent = kes.build_keyent_trial_table(participants)
    os.makedirs(key_entry_dir(run_dir), exist_ok=True)
    df_keyent.to_csv(key_entry_trial_table_path(run_dir), index=False)
    print(f"Saved key-entry trial table ({len(df_keyent)} trials) -> {key_entry_trial_table_path(run_dir)}")
    return df_keyent


def merge_key_entry_strategy(df_participants, df_keyent):
    import key_entry_strategy as kes
    if df_keyent is None or df_keyent.empty:
        print("Warning: empty key-entry trial table - keyent_* features not merged.")
        return df_participants
    feats = kes.build_participant_features(df_keyent)
    # The level stays pooled across panels (key_entry_strategy's own spec); only the
    # >= MIN_PANELS_PER_FEATURE panels rule is applied here (decision Noam 2026-11-29).
    n = df_keyent.groupby("participant")["panel"].nunique().rename(f"keyent{N_PANELS_SUFFIX}")
    feats = feats.merge(n.reset_index(), on="participant", how="left")
    value_cols = [c for c in feats.columns if c.startswith("keyent_") and not c.endswith(N_PANELS_SUFFIX)]
    feats.loc[feats[f"keyent{N_PANELS_SUFFIX}"].fillna(0) < MIN_PANELS_PER_FEATURE, value_cols] = np.nan
    return df_participants.merge(feats, on="participant", how="left")


def run_key_entry_strategy_analysis(df_participants, run_dir, excluded=EXCLUDED_PARTICIPANTS):
    """All key-entry plots, from this run's saved trial table (so it also works in load
    mode), into <run_dir>/key_entry_strategy/: the ternary simplex, the 4 standalone
    breakdown/histogram/regression PNGs, the participant summaries, and one MS-vs-HC
    boxplot + Welch's t-test per category (group_comparison/)."""
    import key_entry_strategy as kes
    try:
        df_keyent = pd.read_csv(key_entry_trial_table_path(run_dir))
    except FileNotFoundError:
        print(f"No key-entry trial table at {key_entry_trial_table_path(run_dir)} - skipping key-entry analysis.")
        return
    out_dir = key_entry_dir(run_dir)
    excluded = list(excluded)
    # Gender carried onto every trial row so key_entry_strategy's summaries (and so every
    # plot's demographics box) report the F/M split.
    if "Gender" in df_participants.columns and "Gender" not in df_keyent.columns:
        df_keyent = df_keyent.merge(df_participants[["participant", "Gender"]], on="participant", how="left")

    summary = kes.plot_strategy_ternary(df_keyent, os.path.join(out_dir, "strategy_ternary.png"), excluded=excluded)
    summary.to_csv(os.path.join(out_dir, "participant_strategy_summary.csv"), index=False)
    kes.build_participant_full_breakdown(df_keyent).to_csv(
        os.path.join(out_dir, "participant_full_breakdown.csv"), index=False)
    kes.build_participant_panel_sd(df_keyent).to_csv(os.path.join(out_dir, "participant_panel_sd.csv"), index=False)
    kes.plot_strategy_breakdown_bar(df_keyent, df_participants, os.path.join(out_dir, "strategy_1_breakdown_bar.png"),
                                    excluded=excluded)
    kes.plot_strategy_histograms(df_keyent, df_participants, os.path.join(out_dir, "strategy_2_histograms.png"),
                                 excluded=excluded)
    kes.plot_strategy_regression_vs_score(df_keyent, df_participants,
                                          os.path.join(out_dir, "strategy_3_regression_mean.png"), excluded=excluded)
    kes.plot_strategy_sd_regression_vs_score(df_keyent, df_participants,
                                             os.path.join(out_dir, "strategy_4_regression_sd.png"), excluded=excluded)

    # With every other group t-test (decision 2026-11-12)
    box_dir = os.path.join(group_t_tests_dir(run_dir), "boxplots")
    os.makedirs(box_dir, exist_ok=True)
    df = df_participants[~df_participants["participant"].isin(excluded)]
    demographics = demographics_text(df)
    for cat in kes.EVENT_CATS:
        feature = f"keyent_{cat}_pct_mean"
        if feature in df.columns:
            plot_group_boxplot_with_ttest(df, feature, f"Key entry: {cat} (% of all trials)",
                                          os.path.join(box_dir, f"{feature}_boxplot.png"), demographics=demographics)
    print(f"Key-entry strategy outputs saved to {out_dir}")


# ============================================================
# 4. WHOLE-PANEL FIXATION DISPERSION (compute mode only)
# ============================================================
def _bcea(positions, p=0.68):
    if len(positions) < 2:
        return 0.0
    x, y = zip(*positions)
    std_x, std_y = np.std(x, ddof=1), np.std(y, ddof=1)
    if std_x == 0 or std_y == 0:
        return 0.0
    rho, _ = pearsonr(x, y)
    k = -np.log(1 - p)
    return 2 * np.pi * k * std_x * std_y * np.sqrt(1 - rho ** 2)


_warned_no_interpolation_mask = set()


def _collect_fixation_bcea_records(participant):
    """Per-INDIVIDUAL-fixation BCEA (each fixation's own microsaccade point cloud) keyed
    by panel, as dicts (fixation_bcea, n_samples_in_bcea, n_interpolated_samples_in_fixation,
    longest_filled_in_stretch) - distinct from trial_features.py's "global" dispersion
    (dispersions_global_bcea/rms, which pools a whole TRIAL's fixations into one cloud).
    Shared by the panel-level/participant-level aggregations and the per-fixation table
    so all read from exactly the same underlying values.

    Interpolation rules (decision 2026-11-10, same as fxsp - see
    saccade_latency_analysis.filled_in_rule and constants.BCEA_MAX_FILLED_IN_*): a
    fixation is left out if it has more than 5 consecutive interpolated samples or
    >= 15% interpolated samples. Interpolated samples are looked up by t in the panel's
    Stage 1 mask (tm.interpolated_t); "consecutive" is along the fixation's own samples
    (FixationHandler skips non-fixation rows such as PSO inside a fixation). Without a
    mask (Stage 1 folders from before 2026-11-10) the rules can't be applied - every
    fixation is kept, n_interpolated is NaN, and a warning is printed once per panel."""
    from saccade_latency_analysis import filled_in_rule
    records_by_panel = {}
    for panel, tm in participant.trial_managers.items():
        interpolated_t = getattr(tm, "interpolated_t", None)
        if interpolated_t is None and (participant.name, panel) not in _warned_no_interpolation_mask:
            _warned_no_interpolation_mask.add((participant.name, panel))
            print(f"  {participant.name}/{panel}: no Stage 1 interpolated-sample mask - "
                  f"BCEA interpolation rules NOT applied (re-run run_preprocessing.py)")
        panel_records = []
        for f in tm.fixations:
            pts = list(zip(f.microsaccades["x"], f.microsaccades["y"]))
            if len(pts) <= 2:
                continue
            if interpolated_t is not None:
                t_int = np.round(f.microsaccades["t"].to_numpy()).astype(np.int64)
                reject, n_filled, longest = filled_in_rule([t in interpolated_t for t in t_int])
                if reject is not None:
                    continue
            else:
                n_filled, longest = np.nan, np.nan
            val = _bcea(pts)
            if not np.isnan(val) and not np.isinf(val):
                panel_records.append({"fixation_bcea": val, "n_samples_in_bcea": len(pts),
                                      "n_interpolated_samples_in_fixation": n_filled,
                                      "longest_filled_in_stretch": longest})
        records_by_panel[panel] = panel_records
    return records_by_panel


def _collect_fixation_bcea_values(participant):
    """Just the BCEA values of _collect_fixation_bcea_records, keyed by panel."""
    return {panel: [r["fixation_bcea"] for r in recs]
            for panel, recs in _collect_fixation_bcea_records(participant).items()}


def compute_fixation_dispersion_by_panel(participants, df_bcea=None):
    """Panel-level (participant x panel) individual-fixation BCEA (decision
    2026-09-27) - previously this only existed collapsed to one number per
    participant (compute_whole_panel_dispersion, pooling every panel together).
    df_bcea: the saved per-fixation table (build_fixation_bcea_table) to aggregate from
    (decision 2026-11-10 - the raw table is saved first, then these features are derived
    from it); None recomputes the values from the TrialManagers."""
    rows = []
    for participant in participants:
        if df_bcea is not None:
            own = df_bcea[df_bcea["participant"] == participant.name]
            values_by_panel = {panel: own.loc[own["panel"] == panel, "fixation_bcea"].tolist()
                               for panel in participant.trial_managers}
        else:
            values_by_panel = _collect_fixation_bcea_values(participant)
        for panel, values in values_by_panel.items():
            if values:
                rows.append({"participant": participant.name, "panel": panel,
                              "fixation_bcea_mean": np.mean(values), "fixation_bcea_std": np.std(values, ddof=1)})
            else:
                rows.append({"participant": participant.name, "panel": panel,
                              "fixation_bcea_mean": np.nan, "fixation_bcea_std": np.nan})
    return pd.DataFrame(rows)


def compute_whole_panel_dispersion(participants, df_bcea=None):
    """Participant-level individual-fixation BCEA, as mean-of-panel-means (decision
    2026-09-29, for consistency with pso_duration/pso_bcea/saccade_latency): each panel's
    own mean fixation_bcea (compute_fixation_dispersion_by_panel) is averaged across
    panels, so every panel counts equally regardless of how many fixations it happened to
    contribute, rather than pooling every raw fixation together. Previously pooled raw
    values directly - superseded by this."""
    panel_df = compute_fixation_dispersion_by_panel(participants, df_bcea=df_bcea)
    # >= MIN_PANELS_PER_FEATURE panels with a value + fixation_bcea_n_panels (decision 2026-11-29)
    return participant_from_panels(panel_df, "fixation_bcea_mean", "fixation_bcea_mean", "fixation_bcea_std")


# ============================================================
# 5. PARTICIPANT TABLE + EXTERNAL MERGES
# ============================================================
def build_participant_table(df_trials, df_panels, participants):
    """Participant level of the trial and panel features (decision Noam 2026-11-29,
    participant_from_panels): <attr>_mean = mean of the panel means (was: mean of all
    trials pooled across panels), <attr>_std = mean of the panel's own trial-to-trial SDs
    (was: SD of the pooled trials), both from >= MIN_PANELS_PER_FEATURE panels with a value.
    Same for mean_typicality(_abs) and the panel slopes. score stays the mean over all of
    the participant's valid panels."""
    parts = [df_panels[["participant"]].drop_duplicates()]
    for attr in TRIAL_FEATURE_ATTRS:
        parts.append(participant_from_panels(df_panels, f"{attr}_mean", f"{attr}_mean", f"{attr}_std",
                                             std_from=f"{attr}_std"))
    # typicality is trial-level only; its panel means are built here (not new panel features)
    typ_panels = (df_trials.groupby(["participant", "panel"])[["typicality", "typicality_abs"]]
                  .agg(["mean", "std"]))
    typ_panels.columns = [f"{c}_{s}" for c, s in typ_panels.columns]
    typ_panels = typ_panels.reset_index()
    parts.append(participant_from_panels(typ_panels, "typicality_mean", "mean_typicality", "typicality_std",
                                         std_from="typicality_std", n_col=f"typicality{N_PANELS_SUFFIX}"))
    parts.append(participant_from_panels(typ_panels, "typicality_abs_mean", "mean_typicality_abs",
                                         "typicality_abs_std", std_from="typicality_abs_std",
                                         n_col=f"typicality_abs{N_PANELS_SUFFIX}"))
    for col in ["first5_last5_slope", "typicality_slope", "typicality_abs_slope"]:
        parts.append(participant_from_panels(df_panels, col, f"{col}_mean"))

    df_participants = parts[0]
    for p in parts[1:]:
        df_participants = df_participants.merge(p, on="participant", how="left", validate="1:1")

    mean_score = df_panels.groupby("participant")["score"].mean().rename("score").reset_index()
    group_lookup = pd.DataFrame([{"participant": p.name, "group": p.group} for p in participants])
    df_participants = df_participants.merge(mean_score, on="participant", how="left")
    df_participants = df_participants.merge(group_lookup, on="participant", how="left")
    return df_participants


def saccade_latency_csv_path(run_dir):
    return os.path.join(non_sdmt_dir(run_dir, "saccade_latency"), "compiled_latencies.csv")


def copy_demographics_table(run_dir, source_xlsx=None):
    """Copy of the behavioral summary table this run merged (decision 2026-11-12), so the
    run folder records exactly which demographics/cognitive-test values it used."""
    import shutil
    source_xlsx = source_xlsx or IDO_TABLE_XLSX
    out_dir = non_sdmt_dir(run_dir, "demographics")
    os.makedirs(out_dir, exist_ok=True)
    try:
        shutil.copy(source_xlsx, out_dir)
        print(f"Demographics table copied: {source_xlsx} -> {out_dir}")
    except Exception as e:
        print(f"Warning: could not copy demographics table {source_xlsx}: {e}")


def copy_saccade_latency_table(run_dir, source_csv=None):
    """Saccade latency is the one feature NOT recomputed from raw on each run (decision
    2026-11-11): the most current standalone table (pipeline_config.
    latest_saccade_latency_csv, e.g. saccade_latency_no_noise_10_11_26) is copied into
    this run's <run_dir>/non_SDMT/saccade_latency/compiled_latencies.csv, and everything
    downstream (the merged feature, its reliability, the live board) reads that copy.
    Returns the copied path, or None if no source table exists."""
    import shutil
    try:
        source_csv = source_csv or pipeline_config.latest_saccade_latency_csv()
    except FileNotFoundError as e:
        print(f"Warning: {e} - saccade_latency_ms_* not merged.")
        return None
    dst = saccade_latency_csv_path(run_dir)
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    shutil.copy(source_csv, dst)
    with open(os.path.join(os.path.dirname(dst), "SOURCE.txt"), "w") as f:
        f.write(f"Copied from {source_csv}\n")
    print(f"Saccade latency table copied: {source_csv} -> {dst}")
    return dst


def merge_saccade_latency(df_participants, saccade_csv):
    if saccade_csv is None:
        print("Warning: no saccade latency table for this run - saccade_latency_ms_* not merged.")
        return df_participants
    try:
        df_lat = pd.read_csv(saccade_csv)
    except Exception as e:
        print(f"Warning: could not load saccade latency CSV: {e}")
        return df_participants

    lat_stats = df_lat.groupby("participant")["saccade_latency_ms"].agg(
        saccade_latency_ms_mean="mean", saccade_latency_ms_std="std"
    ).reset_index()
    return df_participants.merge(lat_stats, on="participant", how="left")


EVENT_DURATION_FEATURES = {"fixation": "fixation_duration_ms", "saccade": "saccade_duration_ms"}


def event_durations_table_path(run_dir):
    return os.path.join(tables_dir(run_dir), "event_durations.csv")


def build_and_save_event_durations(annotation_method, run_dir, date_str=None):
    """Raw long-format table, one row per fixation / saccade (decision 2026-11-12: these
    are features now, replacing the standalone duration analysis). Computed from Stage 1's
    annotated CSVs - the interpolated signal, every sample valid - with
    duration_analysis.build_duration_table (run = consecutive samples with the same
    label; duration = last t - first t). Saved first; features and reliability read it."""
    from duration_analysis import build_duration_table
    df = build_duration_table(annotation_method, date_str=date_str)
    os.makedirs(tables_dir(run_dir), exist_ok=True)
    df.to_csv(event_durations_table_path(run_dir), index=False)
    print(f"Saved event-duration table ({len(df)} events) -> {event_durations_table_path(run_dir)}")
    return df


def merge_event_durations(df_participants, df_durations):
    """fixation_duration_ms_mean/std and saccade_duration_ms_mean/std per participant,
    mean-of-panel-means like pso_duration (decision 2026-09-29): each panel's mean
    duration first, then mean/std across that participant's panels."""
    if df_durations is None or df_durations.empty:
        print("Warning: no fixation/saccade durations found - duration features not merged.")
        return df_participants
    for event_type, feature in EVENT_DURATION_FEATURES.items():
        d = df_durations[df_durations["event_type"] == event_type]
        panel_means = d.groupby(["participant", "panel"])["duration_ms"].mean().reset_index()
        # >= MIN_PANELS_PER_FEATURE panels + <feature>_n_panels (decision 2026-11-29)
        stats = participant_from_panels(panel_means, "duration_ms", f"{feature}_mean", f"{feature}_std")
        df_participants = df_participants.merge(stats, on="participant", how="left")
    return df_participants


def run_event_duration_reliability(run_dir, min_events=MIN_PSO_DURATION_RELIABILITY, df_participants=None):
    """Split-half reliability on the raw per-event durations, as for PSO duration."""
    try:
        df = pd.read_csv(event_durations_table_path(run_dir))
    except FileNotFoundError:
        print(f"No event-duration table at {event_durations_table_path(run_dir)} - skipping its reliability.")
        return
    for event_type, feature in EVENT_DURATION_FEATURES.items():
        d = df[df["event_type"] == event_type].rename(columns={"duration_ms": feature})
        out_dir = os.path.join(run_dir, "reliability", "per_event", f"{event_type}_duration")
        os.makedirs(out_dir, exist_ok=True)
        print(f"Running {event_type}-duration reliability (min_events={min_events})...")
        evaluate_feature_reliability(d, feature, min_events, out_dir, df_participants=df_participants)


def pso_durations_table_path(run_dir):
    return os.path.join(tables_dir(run_dir), "pso_durations.csv")


def pso_bcea_table_path(run_dir):
    return os.path.join(tables_dir(run_dir), "pso_bcea_per_block.csv")


def merge_pso_duration(df_participants, annotation_method, date_str=None, run_dir=None):
    """PSO duration is computed directly from Stage 1's raw annotated CSVs
    (duration_analysis.py), entirely independent of SDMT trial/search structure.
    Participant-level mean/std is mean-of-panel-means (decision 2026-09-29, for
    consistency with fixation_bcea/pso_bcea/saccade_latency): each panel's own mean PSO
    duration is computed first, then averaged/std'd across panels, so every panel counts
    equally regardless of how many PSO blocks it happened to contribute. Previously
    pooled every raw PSO block together directly - superseded by this."""
    from duration_analysis import build_pso_duration_table
    df_pso = build_pso_duration_table(annotation_method, date_str=date_str)
    if df_pso.empty:
        print("Warning: no PSO duration data found.")
        return df_participants
    if run_dir is not None:  # raw table saved (decision 2026-12-01): CV + reliability read it
        os.makedirs(tables_dir(run_dir), exist_ok=True)
        df_pso.to_csv(pso_durations_table_path(run_dir), index=False)

    panel_means = df_pso.groupby(["participant", "panel"])["pso_duration_ms"].mean().reset_index()
    # >= MIN_PANELS_PER_FEATURE panels + pso_duration_ms_n_panels (decision 2026-11-29)
    pso_stats = participant_from_panels(panel_means, "pso_duration_ms", "pso_duration_ms_mean", "pso_duration_ms_std")
    return df_participants.merge(pso_stats, on="participant", how="left")


def merge_pso_bcea(df_panels, df_participants, annotation_method, date_str=None, run_dir=None):
    """Panel- AND participant-level PSO BCEA (dispersion of the raw gaze samples
    within each PSO block) in one pass - one population scan, not two (decision
    2026-09-29). Mirrors fixation_bcea's own panel/participant treatment
    (compute_fixation_dispersion_by_panel / compute_whole_panel_dispersion), but
    computed directly from raw Stage 1 CSVs like PSO duration, not via
    TrialManager/Fixation objects."""
    from duration_analysis import build_pso_bcea_table
    df_pso_bcea = build_pso_bcea_table(annotation_method, date_str=date_str)
    if df_pso_bcea.empty:
        print("Warning: no PSO BCEA data found.")
        return df_panels, df_participants
    if run_dir is not None:  # raw table saved (decision 2026-12-01): CV + reliability read it
        os.makedirs(tables_dir(run_dir), exist_ok=True)
        df_pso_bcea.to_csv(pso_bcea_table_path(run_dir), index=False)

    panel_stats = df_pso_bcea.groupby(["participant", "panel"])["pso_bcea"].agg(
        pso_bcea_mean="mean", pso_bcea_std="std"
    ).reset_index()
    df_panels = df_panels.merge(panel_stats, on=["participant", "panel"], how="left")

    # Participant-level is mean-of-panel-means (decision 2026-09-29, for consistency with
    # fixation_bcea/pso_duration/saccade_latency), not pooled across all raw PSO blocks.
    # >= MIN_PANELS_PER_FEATURE panels + pso_bcea_n_panels (decision 2026-11-29)
    participant_stats = participant_from_panels(panel_stats, "pso_bcea_mean", "pso_bcea_mean", "pso_bcea_std")
    df_participants = df_participants.merge(participant_stats, on="participant", how="left")

    return df_panels, df_participants


def time_budget_trials_path(run_dir):
    return os.path.join(tables_dir(run_dir), "time_budget_trials.csv")


def time_budget_panels_path(run_dir):
    return os.path.join(tables_dir(run_dir), "time_budget_panels.csv")


def build_time_budget_tables(participants, df_panels, run_dir):
    """SDMT time budget (decision Noam 2026-11-29): the gaze-anchored partition
    (sdmt_decomposition/gaze_time_partition.py) of every panel, run on this run's own
    TrialManagers (no second gaze load). Saves two tables first, like the other raw tables:
      time_budget_trials.csv - one row per trial: window, encode_pre / encode_recheck /
                               encode_post / search / rest (ms), target found or merged
      time_budget_panels.csv - one row per panel: sums, time_T_* (/ S, for the exact 90/S
                               decomposition only), time_Ttrial_* (the features),
                               time_Tcoarse_*, missed_target_pct, excluded_time_partition,
                               row-alignment QA
    A panel that fails is logged and skipped (its time-budget features stay NaN)."""
    from sdmt_decomposition import gaze_time_partition as gtp
    rows = []
    for participant in participants:
        for panel, tm in participant.trial_managers.items():
            try:
                rows.append(gtp.partition_trial_manager(tm, participant.name, participant.group, panel,
                                                        tm.panel_length_us))
            except Exception as e:
                print(f"  Time budget failed for {participant.name} - {panel}: {type(e).__name__}: {e}")
    if not rows:
        print("Warning: no time-budget rows - time_Ttrial_* not merged.")
        return None, None
    trials = pd.concat(rows, ignore_index=True)
    scores = df_panels[["participant", "panel", "score"]].rename(columns={"score": "S_panel"})
    panels = gtp.panel_summary(trials, scores)
    os.makedirs(tables_dir(run_dir), exist_ok=True)
    trials.to_csv(time_budget_trials_path(run_dir), index=False)
    panels.to_csv(time_budget_panels_path(run_dir), index=False)
    ex = panels[panels["excluded_time_partition"]]
    print(f"Time budget: {len(panels)} panels; {len(ex)} panels / {ex['participant'].nunique()} participants "
          f"excluded for these features only (> {gtp.MISSED_TARGET_PCT_LIMIT:.0f}% of targets never fixated).")
    return trials, panels


def merge_time_budget(df_panels, df_participants, tb_panels):
    """time_Ttrial_* at panel level (blank in panels excluded by the time-budget rule - for
    these features only) and participant level (_mean / _std across panels, >=
    MIN_PANELS_PER_FEATURE panels, one shared time_Ttrial_n_panels count)."""
    if tb_panels is None:
        return df_panels, df_participants
    vals = tb_panels[["participant", "panel", "excluded_time_partition"] + TIME_BUDGET_FEATURES].copy()
    vals.loc[vals["excluded_time_partition"], TIME_BUDGET_FEATURES] = np.nan
    vals = vals.drop(columns="excluded_time_partition")
    df_panels = df_panels.merge(vals, on=["participant", "panel"], how="left", validate="1:1")
    for i, f in enumerate(TIME_BUDGET_FEATURES):
        stats = participant_from_panels(vals, f, f"{f}_mean", f"{f}_std", n_col=f"time_Ttrial{N_PANELS_SUFFIX}")
        if i:  # all time_Ttrial_* share the same panels - keep one count column
            stats = stats.drop(columns=f"time_Ttrial{N_PANELS_SUFFIX}")
        df_participants = df_participants.merge(stats, on="participant", how="left", validate="1:1")
    return df_panels, df_participants


# ============================================================
# 4b. CV FEATURES, RELIABILITY SUMMARY, HEATMAP EXCLUSIONS (decision Noam 2026-12-01)
# ============================================================
def _first_existing(run_dirs, path_fn):
    """First run_dir (in order) whose path_fn(run_dir) exists - an extension run reads the
    raw tables of the run it extends."""
    for d in run_dirs:
        p = path_fn(d)
        if os.path.exists(p):
            return p
    return None


def _long(df, value_col):
    out = df[["participant", "panel", value_col]].rename(columns={value_col: "value"})
    out["panel"] = out["panel"].astype(str)
    return out.dropna(subset=["value"])


def load_event_values(run_dirs):
    """Per-event raw values (one row per fixation / saccade / PSO / IPI) from the saved
    raw tables: {base feature: long df (participant, panel, value)}. A table that does not
    exist is skipped (printed)."""
    out = {}
    sources = [
        (event_durations_table_path, None),
        (pso_durations_table_path, ("pso_duration_ms", "pso_duration_ms")),
        (pso_bcea_table_path, ("pso_bcea", "pso_bcea")),
        (fixation_bcea_table_path, ("fixation_bcea", "fixation_bcea")),
        (ipi_table_path, ("ipi_ms", "ipi_ms")),
    ]
    for path_fn, spec in sources:
        path = _first_existing(run_dirs, path_fn)
        if path is None:
            print(f"  (no {os.path.basename(path_fn(run_dirs[0]))} in {run_dirs} - skipped)")
            continue
        df = pd.read_csv(path, dtype={"panel": str})
        df = df[~df["participant"].isin(EXCLUDED_PARTICIPANTS)]
        if spec is None:  # event_durations.csv holds fixations and saccades
            for event_type, feature in EVENT_DURATION_FEATURES.items():
                out[feature] = _long(df[df["event_type"] == event_type], "duration_ms")
        else:
            out[spec[0]] = _long(df, spec[1])
    return out


def load_time_budget_trial_values(trials_csv, panels_csv):
    """Per-window time-budget values per item (part / n_targets_in_window; merged windows
    hold > 1 item), panels excluded by the time-budget rule removed - for the CV and the
    trial-level reliability of time_Ttrial_*. {time_Ttrial_<part>: long df}."""
    if not (trials_csv and panels_csv and os.path.exists(trials_csv) and os.path.exists(panels_csv)):
        print("  (no time-budget tables - time_Ttrial_* CV / reliability skipped)")
        return {}
    tt = pd.read_csv(trials_csv, dtype={"panel": str})
    tp = pd.read_csv(panels_csv, dtype={"panel": str})[["participant", "panel", "excluded_time_partition"]]
    tt = tt.merge(tp, on=["participant", "panel"], how="left", validate="m:1")
    keep = (~tt["excluded_time_partition"].fillna(True).astype(bool)) & tt["window_ms"].notna() \
        & (tt["n_targets_in_window"] > 0) & ~tt["participant"].isin(EXCLUDED_PARTICIPANTS)
    tt = tt[keep]
    out = {}
    for part in CV_TIME_BUDGET_PARTS:
        d = tt[["participant", "panel"]].copy()
        d["value"] = tt[f"{part}_ms"] / tt["n_targets_in_window"]
        out[f"time_Ttrial_{part}"] = d.dropna(subset=["value"])
    return out


def trial_values(df_trials):
    d = df_trials[~df_trials["participant"].isin(EXCLUDED_PARTICIPANTS)]
    return {f: _long(d, f) for f in TRIAL_FEATURE_ATTRS if f in d.columns}


def compute_cv_panel_table(values_by_feature, zero_check=()):
    """Panel-level CV (SD / mean, ddof=1) per feature. zero_check: features whose per-trial
    values are checked against CV_MAX_ZERO_FRACTION. Returns (wide panel df with <f>_cv
    columns, list of (feature, reason) skipped)."""
    wide, skipped = None, []
    for feature, d in values_by_feature.items():
        if feature in zero_check:
            zero_frac = float((d["value"] == 0).mean())
            if zero_frac > CV_MAX_ZERO_FRACTION:
                skipped.append((feature, f"{100 * zero_frac:.0f}% of trial values are 0"))
                continue
        stats = d.groupby(["participant", "panel"])["value"].agg(["mean", "std", "count"])
        ok = (stats["count"] >= CV_MIN_VALUES_PER_PANEL) & (stats["mean"] > 0)
        cv = (stats["std"] / stats["mean"]).where(ok).rename(f"{feature}{CV_SUFFIX}").reset_index()
        wide = cv if wide is None else wide.merge(cv, on=["participant", "panel"], how="outer")
    return wide, skipped


def add_cv_features(df_panels, df_participants, df_trials, run_dirs, time_budget_csvs=None, saccade_csv=None):
    """<base>_cv columns at panel and participant level (participant = mean over panels,
    >= MIN_PANELS_PER_FEATURE, plus <base>_cv_n_panels). Saccade latency has no panels:
    its CV is over all of the participant's trials. Returns (df_panels, df_participants,
    cv_columns)."""
    tv = trial_values(df_trials)
    values = {f: tv[f] for f in CV_TRIAL_FEATURES if f in tv}
    values.update(load_event_values(run_dirs))
    values.update(load_time_budget_trial_values(*(time_budget_csvs or (None, None))))
    zero_check = set(CV_TRIAL_FEATURES) | {f"time_Ttrial_{p}" for p in CV_TIME_BUDGET_PARTS}
    panel_cv, skipped = compute_cv_panel_table(values, zero_check=zero_check)
    for f, why in skipped:
        print(f"  CV not computed for {f}: {why} (> {100 * CV_MAX_ZERO_FRACTION:.0f}%)")
    cv_cols = []
    if panel_cv is not None:
        new_cols = [c for c in panel_cv.columns if c.endswith(CV_SUFFIX)]
        df_panels = df_panels.copy()
        df_panels["panel"] = df_panels["panel"].astype(str)
        df_panels = df_panels.drop(columns=[c for c in new_cols if c in df_panels.columns])
        df_panels = df_panels.merge(panel_cv, on=["participant", "panel"], how="left", validate="1:1")
        for col in new_cols:
            stats = participant_from_panels(panel_cv, col, col)
            df_participants = df_participants.drop(columns=[c for c in stats.columns if c != "participant"
                                                            and c in df_participants.columns])
            df_participants = df_participants.merge(stats, on="participant", how="left", validate="1:1")
            cv_cols.append(col)
    if saccade_csv and os.path.exists(saccade_csv):
        lat = pd.read_csv(saccade_csv)
        g = lat.groupby("participant")["saccade_latency_ms"].agg(["mean", "std", "count"])
        cv = (g["std"] / g["mean"]).where((g["count"] >= MIN_SACCADE_LATENCY_RELIABILITY) & (g["mean"] > 0))
        col = f"saccade_latency_ms{CV_SUFFIX}"
        df_participants = df_participants.drop(columns=[col], errors="ignore").merge(
            cv.rename(col).reset_index(), on="participant", how="left", validate="1:1")
        cv_cols.append(col)
    print(f"CV features added ({len(cv_cols)}): {cv_cols}")
    return df_panels, df_participants, cv_cols


def _spearman_brown(r):
    return 2 * r / (1 + r)


def _split_half_record(df, value_col, min_count, l_size, feature, level, basis):
    """The pipeline's own split-half (build_reliability_matrix + calculate_reliability,
    RELIABILITY_REPETITIONS random splits), Spearman-Brown corrected."""
    if df.empty:
        return None
    participants, matrix = build_reliability_matrix(df, value_col, min_count)
    if participants is None:
        return None
    r, _ = calculate_reliability(matrix.astype(float), l_size, RELIABILITY_REPETITIONS, min_count, feature,
                                 plot=False)
    return {"feature": feature, "level": level, "basis": basis, "n": len(participants), "r_raw": r,
            "reliability": _spearman_brown(r)}


def compute_reliability_summary(df_trials, df_panels, df_participants, run_dirs, out_dir,
                                time_budget_csvs=None, saccade_csv=None, markov_panel_csv=None,
                                seed=20261201):
    """One reliability value per participant-level feature (decision Noam 2026-12-01, see
    RELIABILITY_THRESHOLD). A: trial-level features on their trials, per-event features on
    their events; B: features that only exist per panel (slopes, corr-to-mean, _std,
    CVs, Markov PCs, score) on their panel values. Saves reliability_summary.csv +
    reliability_summary.png in out_dir; returns the table."""
    np.random.seed(seed)  # calculate_reliability draws from np.random's global state
    rows = []
    part_cols = set(df_participants.columns)
    # A - trial level
    tv = trial_values(df_trials)
    d_tr = df_trials[~df_trials["participant"].isin(EXCLUDED_PARTICIPANTS)]
    for extra in ("typicality", "typicality_abs"):
        if extra in d_tr.columns:
            tv[extra] = _long(d_tr, extra)
    tv.update(load_time_budget_trial_values(*(time_budget_csvs or (None, None))))
    for f, d in tv.items():
        col = {"typicality": "mean_typicality", "typicality_abs": "mean_typicality_abs"}.get(f, f"{f}_mean")
        if col in part_cols:
            half = MIN_TRIALS_RELIABILITY // 2
            rows.append(_split_half_record(d, "value", MIN_TRIALS_RELIABILITY, half, col, "trial",
                                           f"A: trials, {half} vs {half}"))
    # A - per event
    ev = load_event_values(run_dirs)
    if saccade_csv and os.path.exists(saccade_csv):
        lat = pd.read_csv(saccade_csv).rename(columns={"saccade_latency_ms": "value"})
        ev["saccade_latency_ms"] = lat.loc[~lat["participant"].isin(EXCLUDED_PARTICIPANTS),
                                           ["participant", "value"]].dropna()
    for f, d in ev.items():
        col = f"{f}_mean"
        if col in part_cols:
            k = MIN_SACCADE_LATENCY_RELIABILITY if f == "saccade_latency_ms" else MIN_PSO_DURATION_RELIABILITY
            rows.append(_split_half_record(d, "value", k, k // 2, col, "event", f"A: events, {k // 2} vs {k // 2}"))
    done = {r["feature"] for r in rows if r is not None}
    # B - panel level, for whatever has panel values and no A value
    pan = df_panels[~df_panels["participant"].isin(EXCLUDED_PARTICIPANTS)].copy()
    pan["panel"] = pan["panel"].astype(str)
    if markov_panel_csv and os.path.exists(markov_panel_csv):
        mk = pd.read_csv(markov_panel_csv).rename(columns={"Participant": "participant", "Panel": "panel"})
        mk["panel"] = mk["panel"].astype(str)
        pcs = [c for c in ("PC1", "PC2", "PC3") if c in mk.columns]
        mk = mk[["participant", "panel"] + pcs].rename(columns={c: f"Markov_{c}" for c in pcs})
        pan = pan.drop(columns=[f"Markov_{c}" for c in pcs], errors="ignore").merge(
            mk, on=["participant", "panel"], how="left")
    for c in pan.select_dtypes(include=[np.number]).columns:
        if c in ID_COLS_PANEL or c.endswith(N_PANELS_SUFFIX):
            continue
        col = c if c in part_cols else f"{c}_mean" if f"{c}_mean" in part_cols else None
        if col is None or col in done:
            continue
        d = pan[["participant", c]].dropna()
        for k, L in ((6, 3), (4, 2)):
            participants, _ = build_reliability_matrix(d, c, k)
            if participants is not None and len(participants) >= 10:
                rows.append(_split_half_record(d, c, k, L, col, "panel", f"B: panels, {L} vs {L}"))
                break
        done.add(col)
    summary = pd.DataFrame([r for r in rows if r is not None])
    summary["passes"] = summary["reliability"] >= RELIABILITY_THRESHOLD
    summary["domain"] = summary["feature"].map(lambda f: FEATURE_DOMAIN.get(_domain_base_name(f), "grey"))
    summary = summary.sort_values(["domain", "reliability"], ascending=[True, False]).reset_index(drop=True)
    os.makedirs(out_dir, exist_ok=True)
    summary.to_csv(os.path.join(out_dir, RELIABILITY_SUMMARY_FILE), index=False)
    plot_reliability_summary(summary, os.path.join(out_dir, "reliability_summary.png"),
                             demographics=demographics_text(df_participants[~df_participants["participant"]
                                                                            .isin(EXCLUDED_PARTICIPANTS)]))
    print(f"Reliability summary: {len(summary)} features, {int(summary['passes'].sum())} >= "
          f"{RELIABILITY_THRESHOLD} -> {os.path.join(out_dir, RELIABILITY_SUMMARY_FILE)}")
    return summary


def plot_reliability_summary(summary, out_path, demographics=None):
    """Dot plot: one row per feature (ordered by domain, then value), marker = method
    (o trial, s event, ^ panel), colour = domain, black edge = passes, dashed line =
    RELIABILITY_THRESHOLD."""
    order = [f for d in DOMAIN_ORDER for f in summary.loc[summary["domain"] == d]
             .sort_values("reliability")["feature"]]
    s = summary.set_index("feature").loc[order]
    fig, ax = plt.subplots(figsize=(8, max(4, 0.22 * len(s) + 1.5)))
    marker = {"trial": "o", "event": "s", "panel": "^"}
    for i, (_, r) in enumerate(s.iterrows()):
        ax.scatter(r["reliability"], i, marker=marker[r["level"]], color=DOMAIN_COLORS[r["domain"]],
                   edgecolor="k" if r["passes"] else "none", s=40, zorder=3)
    ax.axvline(RELIABILITY_THRESHOLD, color="k", ls="--", lw=1)
    ax.set_yticks(range(len(s)), [f"{f} (n={int(r['n'])})" for f, r in s.iterrows()], fontsize=7)
    ax.set_xlim(min(-0.1, s["reliability"].min() - 0.05), 1.0)
    ax.set_xlabel("split-half reliability, Spearman-Brown corrected")
    ax.set_title(f"Feature reliability (dashed = {RELIABILITY_THRESHOLD}; o trial split, s event split, "
                 f"^ panel split; colour = domain)", fontsize=9)
    ax.grid(True, axis="x", alpha=0.3)
    annotate_demographics(demographics, on_figure=True)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def reliability_dir(run_dir):
    return os.path.join(run_dir, "reliability")


def load_reliability_summary(run_dir):
    path = os.path.join(reliability_dir(run_dir), RELIABILITY_SUMMARY_FILE)
    return pd.read_csv(path) if os.path.exists(path) else None


def unreliable_features(summary):
    """Features whose reliability is known and below RELIABILITY_THRESHOLD. Features with
    no split-half (tests, demographics, calibration) never count as unreliable."""
    if summary is None:
        return set()
    return set(summary.loc[summary["reliability"] < RELIABILITY_THRESHOLD, "feature"])


def latest_heatmap_exclusions_csv(root=None):
    """The newest live-board export (<Noam_M>/<run>/live_board/exports/
    heatmap_exclusions_<YYYY_MM_DD_HHMMSS>.csv) across all runs - names sort by time."""
    import glob
    root = root or pipeline_config.noam_m_root()
    paths = glob.glob(os.path.join(root, "*", "live_board", "exports", "heatmap_exclusions_*.csv"))
    return max(paths, key=os.path.basename) if paths else None


def load_heatmap_exclusions(path=None):
    """(participant, column) cells to blank (decision Noam 2026-12-01): only in the
    correlation heatmaps / scatters and the feature PCA, only for that column. The board's
    Markov columns (markov_<variant>_PC<k>) map to Markov_PC<k> when <variant> is
    MARKOV_FEATURE_VARIANT; other variants are not features here."""
    path = path or latest_heatmap_exclusions_csv()
    if path is None:
        print("No heatmap exclusions export found - nothing blanked.")
        return None
    ex = pd.read_csv(path)
    prefix = f"markov_{MARKOV_FEATURE_VARIANT}_"
    ex["feature_column"] = ex["column"].map(lambda c: "Markov_" + c[len(prefix):] if c.startswith(prefix)
                                            else None if c.startswith("markov_") else c)
    ex = ex.dropna(subset=["feature_column"]).reset_index(drop=True)
    ex.attrs["source"] = path
    print(f"Heatmap exclusions: {len(ex)} participant x column cells from {path}")
    return ex


def apply_heatmap_exclusions(df, exclusions):
    """Returns (df with those cells NaN, the exclusion rows that matched a column of df)."""
    if exclusions is None or exclusions.empty:
        return df, pd.DataFrame()
    df = df.copy()
    applied = []
    for _, r in exclusions.iterrows():
        col = r["feature_column"]
        mask = df["participant"] == r["participant"]
        if col in df.columns and mask.any():
            df.loc[mask, col] = np.nan
            applied.append(r)
    return df, pd.DataFrame(applied)


def merge_ido_table(df_participants, ido_xlsx=IDO_TABLE_XLSX):
    try:
        df_ido = pd.read_excel(ido_xlsx)
    except Exception as e:
        print(f"Warning: could not load Ido's table: {e}")
        return df_participants

    if "Tobii_Sucks" in df_ido.columns:
        df_ido = df_ido[df_ido["Tobii_Sucks"] != True]  # noqa: E712

    rename_map = {"Patient_ID": "participant", "Group": "group"}
    cols_to_keep = ["Patient_ID", "Group", "Gender", "Age_Years", "Months_Sick",
                    "KD_Total", "CCMT_Acc_Combined", "CFMT_Acc_Combined"]
    cols_to_keep = [c for c in cols_to_keep if c in df_ido.columns]
    df_ido_clean = df_ido[cols_to_keep].rename(columns=rename_map)

    folder_group = None
    if "group" in df_participants.columns:
        folder_group = df_participants.set_index("participant")["group"].to_dict()

    new_cols = [rename_map.get(c, c) for c in cols_to_keep if c != "Patient_ID"]
    df_participants = df_participants.drop(columns=[c for c in new_cols if c in df_participants.columns])

    merged = df_participants.merge(df_ido_clean, on="participant", how="left")
    if folder_group is not None and "group" in merged.columns:
        merged["group"] = merged["group"].fillna(merged["participant"].map(folder_group))
    return merged


def add_encoded_demographics(df_participants):
    df = df_participants.copy()
    if "group" in df.columns:
        df["group_MS"] = df["group"].map({"HC": 0, "MS": 1, "pwMS": 1})
    if "Gender" in df.columns:
        df["Gender_F"] = df["Gender"].map({"M": 0, "Male": 0, "F": 1, "Female": 1})
    return df


# ============================================================
# 6. RUN FOLDER RESOLUTION + SAVE/LOAD
# ============================================================
def _today_str():
    return date_cls.today().strftime("%Y_%m_%d")


def resolve_run_dir(mode, base_dir=OUTPUT_BASE_DIR, load_date=None):
    if mode == "compute":
        run_dir = os.path.join(base_dir, _today_str())
        os.makedirs(run_dir, exist_ok=True)
        return run_dir

    if mode == "load":
        if load_date:
            run_dir = os.path.join(base_dir, load_date)
            if not os.path.isdir(run_dir):
                raise FileNotFoundError(f"No run folder found at {run_dir}")
            return run_dir

        candidates = []
        for name in os.listdir(base_dir):
            path = os.path.join(base_dir, name)
            if os.path.isdir(path) and re.match(r"^\d{4}_\d{2}_\d{2}$", name):
                if os.path.exists(os.path.join(tables_dir(path), "participant_features.csv")):
                    candidates.append(name)
        if not candidates:
            raise FileNotFoundError(f"No previous runs with saved tables found under {base_dir}")
        return os.path.join(base_dir, sorted(candidates)[-1])

    raise ValueError(f"Unknown mode: {mode}")


def save_tables(df_trials, df_panels, df_participants, run_dir):
    out_dir = tables_dir(run_dir)
    os.makedirs(out_dir, exist_ok=True)
    df_trials.to_csv(os.path.join(out_dir, "trial_features.csv"), index=False)
    df_panels.to_csv(os.path.join(out_dir, "panel_features.csv"), index=False)
    df_participants.to_csv(os.path.join(out_dir, "participant_features.csv"), index=False)
    print(f"Saved tables to {out_dir}")


def load_tables(run_dir):
    in_dir = tables_dir(run_dir)
    df_trials = pd.read_csv(os.path.join(in_dir, "trial_features.csv"))
    df_panels = pd.read_csv(os.path.join(in_dir, "panel_features.csv"))
    df_participants = pd.read_csv(os.path.join(in_dir, "participant_features.csv"))
    print(f"Loaded tables from {in_dir}")
    return df_trials, df_panels, df_participants


# ============================================================
# 7. RELIABILITY (trial level + panel level)
# ============================================================
def plot_correlation_hist(array, l_size, subject_amount, feature_name, save_path, demographics=None):
    valid = np.asarray(array)
    valid = valid[~np.isnan(valid)]
    if len(valid) == 0:
        print(f"    Skipping histogram for {feature_name} (L={l_size}): no valid correlations (constant/NaN data).")
        return
    # Small L splits can be mathematically deterministic (same value every repetition);
    # round away float noise (~1e-16) so numpy's histogram binning doesn't choke on a
    # near-zero-but-not-exactly-zero range.
    valid = np.round(valid, 10)

    plt.figure(figsize=(8, 5))
    plt.hist(valid, bins=50, color="skyblue", edgecolor="black", alpha=0.8)
    plt.axvline(np.mean(valid), color="red", linestyle="dashed", linewidth=2, label=f"Mean r: {np.mean(valid):.3f}")
    plt.title(f"{feature_name} - Reliability Distribution (L={l_size})\nOver {len(valid)} repetitions, N={subject_amount}")
    plt.xlabel("Pearson Correlation (r)")
    plt.ylabel("Frequency")
    plt.legend()
    plt.grid(axis="y", alpha=0.5)
    annotate_demographics(demographics)
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()


def plot_random_scatter(half_a, half_b, r_value, feature_name, l_size, iteration, save_path, demographics=None):
    plt.figure(figsize=(6, 6))
    plt.scatter(half_a, half_b, color="teal", alpha=0.7)
    if len(half_a) > 1 and np.std(half_a) > 0:
        z = np.polyfit(half_a, half_b, 1)
        p = np.poly1d(z)
        order = np.argsort(half_a)
        plt.plot(np.array(half_a)[order], p(np.array(half_a)[order]), "r--", alpha=0.8)
    plt.title(f"{feature_name} - Split-Half Scatter\n(L={l_size}, Iteration={iteration}) r={r_value:.3f}")
    plt.xlabel("Mean (Split Half A)")
    plt.ylabel("Mean (Split Half B)")
    plt.grid(True, alpha=0.3)
    annotate_demographics(demographics)
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()


def calculate_reliability(data, l_size, repetitions, min_value, feature_name, save_dir=None, plot=True,
                           extract_scatters=False, demographics=None, return_details=False):
    array_corr = np.zeros(repetitions)
    subjects_amount = len(data)
    random_iters = np.random.choice(repetitions, min(2, repetitions), replace=False) if extract_scatters else []

    all_halves = []
    for i in range(repetitions):
        shuffle = np.random.permutation(np.arange(min_value))
        half_a, half_b = [], []
        for participant_idx in range(subjects_amount):
            half_a.append(np.mean(data[participant_idx][shuffle[:l_size]]))
            half_b.append(np.mean(data[participant_idx][shuffle[l_size:2 * l_size]]))
        r_val = np.corrcoef(half_a, half_b)[0, 1]
        array_corr[i] = r_val
        if return_details:
            all_halves.append((half_a, half_b))

        if i in random_iters and save_dir:
            scatter_path = os.path.join(save_dir, f"{feature_name}_scatter_iter_{i}_L{l_size}.png")
            plot_random_scatter(half_a, half_b, r_val, feature_name, l_size, i, scatter_path, demographics=demographics)

    if plot and save_dir:
        hist_path = os.path.join(save_dir, f"{feature_name}_hist_L{l_size}.png")
        plot_correlation_hist(array_corr, l_size, subjects_amount, feature_name, hist_path, demographics=demographics)

    if return_details:
        # Full per-repetition r distribution + every repetition's two half-means, for
        # consumers that need more than the mean (live_board's stability panel).
        return array_corr, np.array(all_halves)
    return np.mean(array_corr), l_size


def calculate_reliability_distribution(data, max_l, repetitions, min_value, feature_name, demographics=None):
    results = []
    for l_value in range(1, max_l + 1):
        mean_value, _ = calculate_reliability(data, l_value, repetitions, min_value, feature_name, plot=False,
                                               demographics=demographics)
        results.append(mean_value)
    return results


def build_reliability_matrix(df, feature_name, min_count):
    """Participants with >= min_count values of feature_name, and their first min_count
    values as a (participants x min_count) matrix - the input evaluate_feature_reliability
    split-halves. Returns (valid_participants, data_matrix), or (None, None) if fewer than
    3 participants qualify."""
    counts = df.groupby("participant")[feature_name].count()
    valid_participants = counts[counts >= min_count].index.tolist()
    if len(valid_participants) < 3:
        return None, None
    data_matrix = np.array([
        df[df["participant"] == p][feature_name].dropna().values[:min_count]
        for p in valid_participants
    ])
    return valid_participants, data_matrix


def evaluate_feature_reliability(df, feature_name, min_count, out_dir, repetitions=RELIABILITY_REPETITIONS,
                                  df_participants=None):
    valid_participants, data_matrix = build_reliability_matrix(df, feature_name, min_count)
    if valid_participants is None:
        print(f"  Skipping {feature_name}: fewer than 3 participants have >= {min_count} values.")
        return

    max_l = min_count // 2
    if max_l < 1:
        print(f"  Skipping {feature_name}: min_count={min_count} too small for a split-half.")
        return

    feature_dir = os.path.join(out_dir, feature_name)
    os.makedirs(feature_dir, exist_ok=True)
    print(f"  {feature_name} (N={len(valid_participants)}, min_count={min_count})")

    demographics = None
    if df_participants is not None:
        demographics = demographics_text(df_participants[df_participants["participant"].isin(valid_participants)])

    mean_correlations = calculate_reliability_distribution(data_matrix, max_l, repetitions, min_count, feature_name,
                                                             demographics=demographics)

    plt.figure(figsize=(8, 5))
    plt.plot(range(1, max_l + 1), mean_correlations, marker="o", linestyle="-", color="purple")
    plt.title(f"{feature_name} - Reliability Growth Curve")
    plt.xlabel("L size (values per split half)")
    plt.ylabel("Mean Pearson correlation (r)")
    plt.ylim(-0.1, 1.0)
    plt.grid(True, alpha=0.5)
    annotate_demographics(demographics)
    plt.savefig(os.path.join(feature_dir, f"{feature_name}_growth_curve.png"), dpi=150, bbox_inches="tight")
    plt.close()

    calculate_reliability(data_matrix, max_l, repetitions, min_count, feature_name,
                          save_dir=feature_dir, plot=True, extract_scatters=True, demographics=demographics)


def run_trial_reliability(df_trials, run_dir, min_trials=MIN_TRIALS_RELIABILITY, df_participants=None):
    out_dir = os.path.join(run_dir, "reliability", "trial_level")
    os.makedirs(out_dir, exist_ok=True)
    feature_cols = [c for c in df_trials.columns if c not in ID_COLS_TRIAL]
    print(f"Running trial-level reliability (min_trials={min_trials})...")
    for feature in feature_cols:
        evaluate_feature_reliability(df_trials, feature, min_trials, out_dir, df_participants=df_participants)


def run_panel_reliability(df_panels, run_dir, min_panels=MIN_PANELS_RELIABILITY, df_participants=None):
    out_dir = os.path.join(run_dir, "reliability", "panel_level")
    os.makedirs(out_dir, exist_ok=True)
    # fixation_bcea_mean/std are excluded here (decision 2026-09-28: this was computing
    # reliability by split-halving PANELS - only 4-6 per participant - over an ALREADY
    # aggregated mean/std of many raw per-fixation BCEA values, not a real split-half of
    # the underlying per-fixation measurements themselves). run_fixation_bcea_reliability
    # is the corrected version, mirroring run_saccade_latency_reliability's pattern:
    # split-half over the raw per-fixation values directly.
    exclude_here = ID_COLS_PANEL | {"fixation_bcea_mean", "fixation_bcea_std"}
    feature_cols = [c for c in df_panels.select_dtypes(include=[np.number]).columns if c not in exclude_here]
    print(f"Running panel-level reliability (min_panels={min_panels})...")
    for feature in feature_cols:
        evaluate_feature_reliability(df_panels, feature, min_panels, out_dir, df_participants=df_participants)


def build_fixation_bcea_table(participants):
    """Raw, long-format table (one row per individual fixation's BCEA value) - the
    correct basis for split-half reliability, as opposed to the already-aggregated
    fixation_bcea_mean/std columns in df_panels/df_participants. Same shape as
    compiled_latencies.csv (saccade latency's own raw table)."""
    rows = []
    for participant in participants:
        for panel, records in _collect_fixation_bcea_records(participant).items():
            for i, r in enumerate(records):
                rows.append({"participant": participant.name, "group": participant.group, "panel": panel,
                             "fixation_order": i, **r})
    return pd.DataFrame(rows, columns=["participant", "group", "panel", "fixation_order", "fixation_bcea",
                                       "n_samples_in_bcea", "n_interpolated_samples_in_fixation",
                                       "longest_filled_in_stretch"])


def fixation_bcea_table_path(run_dir):
    return os.path.join(non_sdmt_dir(run_dir, "fixation_bcea"), "fixation_bcea_per_fixation.csv")


def save_fixation_bcea_table(df_bcea, run_dir):
    path = fixation_bcea_table_path(run_dir)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    df_bcea.to_csv(path, index=False)
    print(f"Saved per-fixation BCEA table ({len(df_bcea)} fixations, "
          f"{df_bcea['participant'].nunique()} participants) -> {path}")
    return path


def _collect_ipi_values(participant):
    """Inter-press interval (IPI, decision 2026-11-29): like fixation_bcea, a flat list
    of values PER PANEL pooling across the whole panel regardless of trial boundaries -
    every consecutive gap between two REAL press confirmations (presses[i].time -
    presses[i-1].time), in ms. The two synthetic boundary presses (PanelMessages'
    idx=0 "panel start" and the final "panel end" marker) are dropped first, so neither
    "time to the first real press" nor "time after the last real press to panel end" is
    included - only gaps between two actual answer confirmations count."""
    values_by_panel = {}
    for panel, tm in participant.trial_managers.items():
        presses = sorted(tm.presses, key=lambda p: p.idx)
        real_presses = presses[1:-1] if len(presses) > 2 else []
        ipis_ms = [(real_presses[i].time - real_presses[i - 1].time) / 1000.0
                   for i in range(1, len(real_presses))]
        values_by_panel[panel] = ipis_ms
    return values_by_panel


def build_ipi_table(participants):
    """Raw, long-format table (one row per inter-press interval) - the basis for both
    the panel/participant aggregates below and (if needed later) split-half reliability,
    same shape convention as compiled_latencies.csv / the per-fixation BCEA table."""
    rows = []
    for participant in participants:
        for panel, values in _collect_ipi_values(participant).items():
            for i, v in enumerate(values):
                rows.append({"participant": participant.name, "group": participant.group,
                             "panel": panel, "ipi_order": i, "ipi_ms": v})
    return pd.DataFrame(rows, columns=["participant", "group", "panel", "ipi_order", "ipi_ms"])


def ipi_table_path(run_dir):
    return os.path.join(non_sdmt_dir(run_dir, "ipi"), "ipi_per_event.csv")


def save_ipi_table(df_ipi, run_dir):
    path = ipi_table_path(run_dir)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    df_ipi.to_csv(path, index=False)
    print(f"Saved per-event IPI table ({len(df_ipi)} intervals, "
          f"{df_ipi['participant'].nunique()} participants) -> {path}")
    return path


def compute_ipi_by_panel(participants, df_ipi=None):
    """Panel-level (participant x panel) IPI - mirrors compute_fixation_dispersion_by_panel.
    df_ipi: the saved per-event table (build_ipi_table) to aggregate from; None
    recomputes from the TrialManagers directly."""
    rows = []
    for participant in participants:
        if df_ipi is not None:
            own = df_ipi[df_ipi["participant"] == participant.name]
            values_by_panel = {panel: own.loc[own["panel"] == panel, "ipi_ms"].tolist()
                               for panel in participant.trial_managers}
        else:
            values_by_panel = _collect_ipi_values(participant)
        for panel, values in values_by_panel.items():
            if values:
                rows.append({"participant": participant.name, "panel": panel,
                             "ipi_ms_mean": np.mean(values), "ipi_ms_std": np.std(values, ddof=1)})
            else:
                rows.append({"participant": participant.name, "panel": panel,
                             "ipi_ms_mean": np.nan, "ipi_ms_std": np.nan})
    return pd.DataFrame(rows)


def compute_whole_ipi(participants, df_ipi=None):
    """Participant-level IPI, mean-of-panel-means (decision 2026-09-29's convention,
    applied here too) - mirrors compute_whole_panel_dispersion exactly."""
    panel_df = compute_ipi_by_panel(participants, df_ipi=df_ipi)
    # >= MIN_PANELS_PER_FEATURE panels with a value + ipi_ms_n_panels (decision 2026-11-29)
    return participant_from_panels(panel_df, "ipi_ms_mean", "ipi_ms_mean", "ipi_ms_std")


def _collect_calibration_values(participant):
    """calibration_accuracy_deg / calibration_std, per panel (decision 2026-11-29):
    from that panel's stored calibration_info (participant.trial_managers[panel]
    .calibration_info, attached in build_trial_managers) - the same per-event Data
    Quality parse the preprocessing accuracy-exclusion gate already uses
    (ACCURACY_EXCLUSION_THRESHOLD_DEG), just continuous values rather than a pass/fail
    threshold. Each metric is the MEAN of the left and right eye's own 'average' value
    (not the exclusion gate's own "use whichever eye is better" convention - this is a
    deliberately different, overall-session-quality view). NaN if calibration_info is
    missing/malformed for that panel, or if neither eye has that metric."""
    values_by_panel = {}
    for panel, tm in participant.trial_managers.items():
        info = getattr(tm, "calibration_info", None)
        if not info:
            values_by_panel[panel] = (np.nan, np.nan)
            continue
        accs, stds = [], []
        for eye in ("left", "right"):
            avg = (info.get(eye) or {}).get("average") or {}
            if avg.get("acc") is not None:
                accs.append(avg["acc"])
            if avg.get("std") is not None:
                stds.append(avg["std"])
        values_by_panel[panel] = (np.mean(accs) if accs else np.nan, np.mean(stds) if stds else np.nan)
    return values_by_panel


def compute_calibration_features(participants):
    """Participant-level only (decision 2026-11-29, no panel-level column): each
    panel's (left+right)/2 accuracy/std (_collect_calibration_values), averaged again
    across the participant's own panels - collapses to one number per participant even
    when a participant's panels span more than one calibration event (different
    recording days), and is a no-op average when (as is typical) all of a participant's
    panels share the same single calibration event."""
    rows = []
    for participant in participants:
        panel_values = list(_collect_calibration_values(participant).values())
        accs = [a for a, s in panel_values if not np.isnan(a)]
        stds = [s for a, s in panel_values if not np.isnan(s)]
        rows.append({
            "participant": participant.name,
            "calibration_accuracy_deg": np.mean(accs) if accs else np.nan,
            "calibration_std": np.mean(stds) if stds else np.nan,
        })
    return pd.DataFrame(rows)


def run_fixation_bcea_reliability(run_dir, df_bcea=None, min_trials=MIN_FIXATION_BCEA_RELIABILITY,
                                   df_participants=None):
    """Split-half reliability of individual-fixation BCEA, computed the same way as
    run_saccade_latency_reliability: on the raw long-format table (one row per
    fixation, not per panel), reusing evaluate_feature_reliability directly on the raw
    values (decision 2026-09-28, correcting the previous panel-level treatment).
    df_bcea=None reads this run's saved fixation_bcea_per_fixation.csv (decision
    2026-11-10), so this also works in "load" mode."""
    if df_bcea is None:
        try:
            df_bcea = pd.read_csv(fixation_bcea_table_path(run_dir))
        except FileNotFoundError:
            print(f"No saved per-fixation BCEA table at {fixation_bcea_table_path(run_dir)} - "
                  f"skipping fixation BCEA reliability.")
            return
    if df_bcea.empty:
        print("No fixation BCEA values found - skipping fixation BCEA reliability.")
        return

    out_dir = os.path.join(run_dir, "reliability", "per_event", "fixation_bcea")
    os.makedirs(out_dir, exist_ok=True)
    print(f"Running fixation-BCEA reliability (min_trials={min_trials})...")
    evaluate_feature_reliability(df_bcea, "fixation_bcea", min_trials, out_dir, df_participants=df_participants)


def run_saccade_latency_reliability(run_dir, saccade_csv=None,
                                     min_trials=MIN_SACCADE_LATENCY_RELIABILITY,
                                     df_participants=None):
    """
    Split-half reliability of saccade_latency_ms (compiled_latencies.csv is long-format:
    one row per participant per trial - each participant has many trials, same shape as
    df_trials, just from the fxsp task via saccade_latency_analysis). saccade_csv=None
    reads this run's own <run_dir>/saccade_latency/compiled_latencies.csv. Reuses evaluate_feature_reliability,
    the same bootstrap-permutation split-half methodology (random per-participant reshuffle,
    correlate half-1 vs half-2 means across participants, repeated RELIABILITY_REPETITIONS
    times) already used for trial-/panel-level features - this also gives a reliability
    growth curve and scatterplots, which the one-off notebook version did not.
    """
    saccade_csv = saccade_csv or saccade_latency_csv_path(run_dir)
    try:
        df_lat = pd.read_csv(saccade_csv)
    except Exception as e:
        print(f"Warning: could not load saccade latency CSV for reliability: {e}")
        return

    out_dir = os.path.join(run_dir, "reliability", "per_event", "saccade_latency")
    os.makedirs(out_dir, exist_ok=True)
    print(f"Running saccade-latency reliability (min_trials={min_trials})...")
    evaluate_feature_reliability(df_lat, "saccade_latency_ms", min_trials, out_dir, df_participants=df_participants)


def run_pso_duration_reliability(annotation_method, run_dir, date_str=None,
                                  min_trials=MIN_PSO_DURATION_RELIABILITY, df_participants=None):
    """Same treatment as run_saccade_latency_reliability/run_fixation_bcea_reliability
    (decision 2026-09-28): split-half reliability computed directly on the raw
    per-PSO-block duration values, not an already-aggregated mean/std."""
    from duration_analysis import build_pso_duration_table
    df_pso = build_pso_duration_table(annotation_method, date_str=date_str)
    if df_pso.empty:
        print("No PSO duration values found - skipping PSO reliability.")
        return

    out_dir = os.path.join(run_dir, "reliability", "per_event", "pso_duration")
    os.makedirs(out_dir, exist_ok=True)
    print(f"Running PSO-duration reliability (min_trials={min_trials})...")
    evaluate_feature_reliability(df_pso, "pso_duration_ms", min_trials, out_dir, df_participants=df_participants)


# ============================================================
# 8. CORRELATION HEATMAPS + SIGNIFICANT SCATTERPLOTS
# ============================================================
def _select_feature_columns(df, extra_exclude=()):
    exclude = ID_COLS_PARTICIPANT | set(extra_exclude)
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    # <feature>_n_panels columns are bookkeeping (decision 2026-11-29), never features
    cols = [c for c in numeric_cols if c not in exclude and not c.endswith(N_PANELS_SUFFIX)]
    return [c for c in cols if df[c].dropna().nunique() > 1]  # drop zero-variance columns


def compute_correlation_matrix(df, features):
    corr = pd.DataFrame(np.nan, index=features, columns=features)
    pval = pd.DataFrame(np.nan, index=features, columns=features)
    annot = pd.DataFrame("", index=features, columns=features)

    for col1 in features:
        for col2 in features:
            if col1 == col2:
                corr.loc[col1, col2] = 1.0
                pval.loc[col1, col2] = 0.0
                annot.loc[col1, col2] = "1.00"
                continue

            valid = df[[col1, col2]].dropna()
            if len(valid) > 2:
                r, p = pearsonr(valid[col1], valid[col2])
                corr.loc[col1, col2] = r
                pval.loc[col1, col2] = p
                stars = "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else ""
                annot.loc[col1, col2] = f"{r:.2f}{stars}"
            else:
                annot.loc[col1, col2] = "NaN"
    return corr, pval, annot


def plot_heatmap(corr, annot, title, out_path, demographics=None):
    n = len(corr)
    cmap = LinearSegmentedColormap.from_list("custom_blue_red", ["blue", "white", "red"], N=256)
    mask = np.eye(n, dtype=bool)

    plt.figure(figsize=(max(10, n * 0.6), max(8, n * 0.5)))
    plt.gca().set_facecolor("black")
    sns.heatmap(corr, annot=annot, fmt="", cmap=cmap, vmin=-1, vmax=1, mask=mask,
                linewidths=0.5, linecolor="gray", cbar_kws={"label": "Pearson Correlation (r)"})
    plt.title(f"{title}\n* p<0.05, ** p<0.01, *** p<0.001", fontsize=14, pad=20)
    plt.xticks(rotation=45, ha="right", fontsize=8)
    plt.yticks(fontsize=8)
    annotate_demographics(demographics, on_figure=True)
    plt.tight_layout()
    plt.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close()


def plot_significant_scatterplots(df, features, corr, pval, out_dir, score_col="score", demographics=None,
                                  only_pairs_with=None):
    """only_pairs_with: a set of columns - draw only significant pairs involving at least
    one of them (e.g. features added to an existing run); None draws every significant pair."""
    os.makedirs(out_dir, exist_ok=True)
    count = 0
    for i in range(len(features)):
        for j in range(i + 1, len(features)):
            col1, col2 = features[i], features[j]
            if only_pairs_with is not None and col1 not in only_pairs_with and col2 not in only_pairs_with:
                continue
            p_val = pval.loc[col1, col2]
            r_val = corr.loc[col1, col2]
            if pd.isna(p_val) or p_val >= 0.05:
                continue
            count += 1

            plt.figure(figsize=(8, 6))
            has_score = score_col in df.columns and df[score_col].notna().any()
            if has_score:
                scatter = plt.scatter(df[col1], df[col2], c=df[score_col], cmap="viridis",
                                       s=60, edgecolors="black", alpha=0.8)
                cbar = plt.colorbar(scatter)
                cbar.set_label(f"Mean {score_col}", rotation=270, labelpad=15)
            else:
                plt.scatter(df[col1], df[col2], color="teal", s=60, edgecolors="black", alpha=0.8)

            valid = df[[col1, col2]].dropna()
            if len(valid) > 2 and valid[col1].std() > 0:
                z = np.polyfit(valid[col1], valid[col2], 1)
                p_line = np.poly1d(z)
                x_vals = np.linspace(df[col1].min(), df[col1].max(), 100)
                plt.plot(x_vals, p_line(x_vals), "k--", alpha=0.5)

            stars = "***" if p_val < 0.001 else "**" if p_val < 0.01 else "*"
            plt.title(f"{col1}\nvs\n{col2}\nr = {r_val:.3f} {stars}", pad=15)
            plt.xlabel(col1)
            plt.ylabel(col2)
            plt.grid(True, alpha=0.3)
            annotate_demographics(demographics)

            fname = f"scatter_{col1}_vs_{col2}.png".replace("/", "_")
            plt.savefig(os.path.join(out_dir, fname), dpi=150, bbox_inches="tight")
            plt.close()
    return count


def run_correlation_analysis(df_participants, run_dir, excluded=EXCLUDED_PARTICIPANTS):
    base = df_participants[~df_participants["participant"].isin(excluded)].copy()

    for name, mask_fn in CORRELATION_SUBSETS.items():
        subset = base[mask_fn(base)].copy()
        if len(subset) < 5:
            print(f"Skipping correlation subset '{name}': only {len(subset)} participants.")
            continue

        # correlations/all_features/<subset>/ (decision 2026-11-11), next to the three
        # colored by_domain / by_measure_type / by_cluster organizations
        out_dir = os.path.join(run_dir, "correlations", "all_features", name)
        os.makedirs(out_dir, exist_ok=True)

        features = _select_feature_columns(subset)
        if "saccade_latency_ms_mean" in features:
            print(f"  '{name}': saccade_latency_ms_mean included in heatmap "
                  f"(N with data={subset['saccade_latency_ms_mean'].notna().sum()}/{len(subset)}).")
        else:
            reason = ("column missing (merge_saccade_latency didn't run or found no rows)"
                       if "saccade_latency_ms_mean" not in subset.columns
                       else "excluded - fewer than 2 non-null values in this subset")
            print(f"  WARNING: '{name}': saccade_latency_ms_mean NOT in heatmap ({reason}).")
        corr, pval, annot = compute_correlation_matrix(subset, features)
        corr.to_csv(os.path.join(out_dir, "correlation_values.csv"))
        demographics = demographics_text(subset)
        plot_heatmap(corr, annot, f"Feature Correlations - {name} (N={len(subset)})",
                     os.path.join(out_dir, "heatmap.png"), demographics=demographics)

        n_sig = plot_significant_scatterplots(subset, features, corr, pval, os.path.join(out_dir, "scatterplots"),
                                               demographics=demographics)
        print(f"Correlation subset '{name}': N={len(subset)}, {len(features)} features, {n_sig} significant scatterplots.")


# Decision 2026-09-27: a second, smaller feature set for run_correlation_analysis_reduced
# - drops every "_std" column (means only) plus unique_counts_per_trial and
# dispersions_global_rms entirely, on top of _select_feature_columns' usual filtering.
# mean_typicality is back in (decision 2026-11-12) - typicality_std still drops via the
# plain "_std" suffix rule below, consistent with every other feature's std column.
REDUCED_CORR_EXCLUDE = {"unique_counts_per_trial_mean",
                         "unique_counts_per_trial_std", "dispersions_global_rms_mean", "dispersions_global_rms_std"}


def _reduced_feature_columns(df, extra_exclude=()):
    cols = _select_feature_columns(df, extra_exclude=extra_exclude)
    return [c for c in cols if not c.endswith("_std") and c not in REDUCED_CORR_EXCLUDE]


def run_correlation_analysis_reduced(df_participants, run_dir, excluded=EXCLUDED_PARTICIPANTS,
                                       subset_names=("all", "MS", "HC")):
    """Same mechanism as run_correlation_analysis, but with the reduced feature set (no
    _std columns, no typicality/unique-counts/global-RMS-dispersion) - written to
    correlations/reduced/<subset>/, alongside correlations/<subset>/. Only a few
    subsets by default (decision 2026-09-28: all/MS/HC)."""
    base = df_participants[~df_participants["participant"].isin(excluded)].copy()

    for name in subset_names:
        subset = base[CORRELATION_SUBSETS[name](base)].copy()
        if len(subset) < 5:
            print(f"Skipping reduced correlation subset '{name}': only {len(subset)} participants.")
            continue

        out_dir = os.path.join(run_dir, "correlations", "reduced", name)
        os.makedirs(out_dir, exist_ok=True)

        features = _reduced_feature_columns(subset)
        corr, pval, annot = compute_correlation_matrix(subset, features)
        corr.to_csv(os.path.join(out_dir, "correlation_values.csv"))
        demographics = demographics_text(subset)
        plot_heatmap(corr, annot, f"Feature Correlations - reduced/{name} (N={len(subset)})",
                     os.path.join(out_dir, "heatmap.png"), demographics=demographics)

        n_sig = plot_significant_scatterplots(subset, features, corr, pval, os.path.join(out_dir, "scatterplots"),
                                               demographics=demographics)
        print(f"Correlation subset 'reduced/{name}': N={len(subset)}, {len(features)} features, "
              f"{n_sig} significant scatterplots.")


# ============================================================
# 8b. DOMAIN-GROUPED / COLOR-CODED CORRELATION HEATMAP
# ============================================================
# Feature -> cognitive/functional domain, per the user's own categorization
# (2026-10-29): oculomotor features = yellow, memory/recognition features = "red"
# (true base color magenta), information-processing-speed features = "blue" (true base
# color cyan) - these three are the real base colors being mixed. A feature that blends
# two domains gets the intuitive color-wheel mix of its two colors (red+yellow=orange,
# red+blue=purple, yellow+blue=green); a feature blending all three gets brown.
# Demographic/composite (non-domain) variables are grey; `score` is handled separately -
# always last, bold, not colored into any domain.
FEATURE_DOMAIN = {
    # red = memory
    "num_of_searches_per_trial": "red",
    "revisits_per_trial": "red",
    "first5_last5_slope": "red",
    "typicality_slope": "red",
    "typicality_abs_slope": "red",
    "CCMT_Acc_Combined": "red",
    "CFMT_Acc_Combined": "red",
    # yellow = motor
    "fixation_bcea": "yellow",
    "pso_bcea": "yellow",
    "saccade_latency_ms": "yellow",
    "pso_duration_ms": "yellow",
    "fixation_duration_ms": "yellow",
    "saccade_duration_ms": "yellow",
    # orange = motor + memory
    "search_distance_per_trial": "orange",
    # blue = information processing
    "time_in_relevant_fixations_ms": "blue",
    # purple = memory + information processing
    "symbol_counts_per_trial": "purple",
    # derived from symbol_counts_per_trial's trajectory - inherit its domain (decision 2026-11-09)
    "symbols_corr_to_mean": "purple",
    # key-entry strategy (decision 2026-11-11): where gaze first enters the key relative to
    # the remembered target location - memory-driven, like num_of_searches/revisits
    "keyent_memory_pct": "red",
    "keyent_proximity_pct": "red",
    "keyent_undershoot_pct": "red",
    "keyent_overshoot_pct": "red",
    "keyent_away_pct": "red",
    "typicality": "purple",
    # green = information processing + motor
    "dispersions_global_bcea": "green",
    "KD_Total": "green",
    # brown = motor + memory + information processing
    "fixation_counts_per_trial": "brown",
    "trial_in_search_durations_ms": "brown",
    "ipi_ms": "brown",
    # grey = other (demographic / composite, not a cognitive-domain feature)
    "Age_Years": "grey",
    # SDMT time budget (decision 2026-11-29; domains as Phase B, Noam 2026-11-29)
    "time_Ttrial_encode_pre": "blue",
    "time_Ttrial_encode_recheck": "purple",
    "time_Ttrial_encode_post": "purple",
    "time_Ttrial_search": "brown",
    "time_Ttrial_window": "brown",
    "time_Ttrial_rest": "grey",
    "Markov_PC1": "grey",
    "Markov_PC2": "grey",
    "Markov_PC3": "grey",
    "mean_typicality": "grey",
    "mean_typicality_abs": "grey",
    "calibration_accuracy_deg": "grey",
    "calibration_std": "grey",
}

# Dropped from this heatmap entirely (decision 2026-10-29): clinical/demographic
# covariate and encoded-dummy columns that aren't cognitive-domain features, on top of
# the pre-existing REDUCED_CORR_EXCLUDE set (typicality/unique_counts/
# dispersions_global_rms - "noise, not analyzed").
DOMAIN_HEATMAP_EXTRA_EXCLUDE = {"Months_Sick", "group_MS", "Gender_F"}

# Left-to-right/top-to-bottom order (the "gradient"): pure motor -> motor+memory mix ->
# pure memory -> memory+info mix -> pure info -> info+motor mix -> all-three mix ->
# other -> score (score appended separately, always last).
DOMAIN_ORDER = ["yellow", "orange", "red", "purple", "blue", "green", "brown", "grey"]
DOMAIN_COLORS = {
    "yellow": "#B8960B",
    "orange": "#E07B00",
    "red": "#D6006D",
    "purple": "#8E3BC7",
    "blue": "#0087A8",
    "green": "#2E8B57",
    "brown": "#8B5A2B",
    "grey": "#767676",
}
DOMAIN_LABELS = {
    "yellow": "Motor",
    "orange": "Motor + Memory",
    "red": "Memory",
    "purple": "Memory + Information Processing",
    "blue": "Information Processing",
    "green": "Information Processing + Motor",
    "brown": "Motor + Memory + Information Processing",
    "grey": "Other (demographic / composite)",
}
SCORE_COLOR = "black"


def _domain_base_name(col):
    """Strips the aggregation suffix/prefix so a feature's _std (and mean_typicality /
    typicality_std) variant inherits its base feature's FEATURE_DOMAIN/MEASURE_TYPE
    entry (decision 2026-11-09) instead of falling through to grey/other."""
    # _cv (decision 2026-12-01) inherits its base feature's domain/source too
    for suffix in ("_mean", "_std", CV_SUFFIX):
        if col.endswith(suffix):
            return col[: -len(suffix)]
    return col[len("mean_"):] if col.startswith("mean_") else col


def _order_features_by_domain(features):
    """Buckets `features` (already-selected column names) by cognitive domain and
    returns them concatenated in DOMAIN_ORDER, with 'score' always last. A feature with
    no entry in FEATURE_DOMAIN (e.g. a new one added later without updating this
    mapping) falls into 'grey' with a printed warning, rather than silently
    disappearing from the heatmap or crashing."""
    buckets = {d: [] for d in DOMAIN_ORDER}
    score_col = None
    for col in features:
        if col == "score":
            score_col = col
            continue
        domain = FEATURE_DOMAIN.get(_domain_base_name(col))
        if domain is None:
            print(f"Warning: '{col}' has no domain mapping - defaulting to grey. "
                  f"Add it to FEATURE_DOMAIN if it belongs to a real domain.")
            domain = "grey"
        buckets[domain].append(col)

    ordered = [c for d in DOMAIN_ORDER for c in buckets[d]]
    if score_col is not None:
        ordered.append(score_col)
    return ordered


def _draw_colored_correlation_heatmap(corr, annot, feature_order, title, out_path, color_fn,
                                        legend_handles, legend_title="Feature group",
                                        demographics=None, bold_fn=lambda f: f == "score"):
    """Shared drawing core behind every colored/reordered correlation heatmap variant
    (domain, measure-type, importance) - same correlation-value coloring throughout
    (red=positive/blue=negative, unchanged per decision 2026-10-29); only the per-label
    color/bold rule and legend differ by organization, passed in by the caller."""
    corr = corr.loc[feature_order, feature_order]
    annot = annot.loc[feature_order, feature_order]
    n = len(corr)
    cmap = LinearSegmentedColormap.from_list("custom_blue_red", ["blue", "white", "red"], N=256)
    mask = np.eye(n, dtype=bool)

    plt.figure(figsize=(max(12, n * 0.65), max(9, n * 0.55)))
    plt.gca().set_facecolor("black")
    ax = sns.heatmap(corr, annot=annot, fmt="", cmap=cmap, vmin=-1, vmax=1, mask=mask,
                      linewidths=0.5, linecolor="gray", cbar_kws={"label": "Pearson Correlation (r)"},
                      annot_kws={"size": 6})
    plt.title(f"{title}\n* p<0.05, ** p<0.01, *** p<0.001", fontsize=14, pad=20)
    plt.xticks(rotation=45, ha="right", fontsize=8)
    plt.yticks(fontsize=8)

    for label in list(ax.get_xticklabels()) + list(ax.get_yticklabels()):
        feat = label.get_text()
        label.set_color(color_fn(feat))
        if bold_fn(feat):
            label.set_fontweight("bold")

    plt.legend(handles=legend_handles, bbox_to_anchor=(1.3, 1), loc="upper left",
               fontsize=8, title=legend_title, frameon=True)

    annotate_demographics(demographics, on_figure=True)
    plt.tight_layout()
    plt.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close()


def plot_domain_grouped_heatmap(corr, annot, feature_order, title, out_path, demographics=None):
    """Thin wrapper over _draw_colored_correlation_heatmap for the cognitive-domain
    organization: axis labels colored/bolded by domain, with a domain legend."""
    def color_fn(feat):
        return SCORE_COLOR if feat == "score" else DOMAIN_COLORS[FEATURE_DOMAIN.get(_domain_base_name(feat), "grey")]

    legend_handles = [Patch(facecolor=DOMAIN_COLORS[d], label=DOMAIN_LABELS[d]) for d in DOMAIN_ORDER]
    legend_handles.append(Patch(facecolor=SCORE_COLOR, label="Score"))
    _draw_colored_correlation_heatmap(corr, annot, feature_order, title, out_path, color_fn,
                                       legend_handles, legend_title="Feature domain", demographics=demographics)


def run_domain_grouped_correlation_analysis(df_participants, run_dir, excluded=EXCLUDED_PARTICIPANTS,
                                              subset_names=("all", "MS", "HC")):
    """Domain-organized version of run_correlation_analysis_reduced: same reduced
    feature set (means only, typicality/unique_counts/dispersions_global_rms dropped),
    plus Months_Sick/group_MS/Gender_F dropped (decision 2026-10-29: clinical covariate
    and dummy-encoded columns, not cognitive-domain features) - features are grouped and
    ordered by cognitive domain with colored/bolded axis labels and a domain legend,
    written to correlations/by_domain/<subset>/."""
    base = df_participants[~df_participants["participant"].isin(excluded)].copy()

    for name in subset_names:
        subset = base[CORRELATION_SUBSETS[name](base)].copy()
        if len(subset) < 5:
            print(f"Skipping domain-grouped correlation subset '{name}': only {len(subset)} participants.")
            continue

        out_dir = os.path.join(run_dir, "correlations", "by_domain", name)
        os.makedirs(out_dir, exist_ok=True)

        features = _reduced_feature_columns(subset, extra_exclude=DOMAIN_HEATMAP_EXTRA_EXCLUDE)
        ordered_features = _order_features_by_domain(features)
        corr, pval, annot = compute_correlation_matrix(subset, ordered_features)
        corr.to_csv(os.path.join(out_dir, "correlation_values.csv"))
        demographics = demographics_text(subset)
        plot_domain_grouped_heatmap(corr, annot, ordered_features,
                                     f"Feature Correlations by Domain - {name} (N={len(subset)})",
                                     os.path.join(out_dir, "heatmap.png"), demographics=demographics)

        n_sig = plot_significant_scatterplots(subset, ordered_features, corr, pval,
                                               os.path.join(out_dir, "scatterplots"), demographics=demographics)
        print(f"Domain-grouped correlation subset '{name}': N={len(subset)}, {len(ordered_features)} features, "
              f"{n_sig} significant scatterplots.")


# ============================================================
# 8c. CORRELATION-CLUSTERED HEATMAP (second organization, decision 2026-10-29)
# ============================================================
def _order_features_by_clustering(corr, absolute=False):
    """Seriation by hierarchical clustering + optimal leaf ordering (Friendly, 2002,
    'Corrgrams: Exploratory Displays for Correlation Matrices', The American
    Statistician 56(4):316-324 - the standard reference for reordering a correlation
    matrix so correlated blocks of features sit together). Dissimilarity = 1 - r, so
    strongly positively correlated features end up close together and strongly
    negatively correlated ones end up far apart; average-linkage clustering, then
    optimal leaf ordering (Bar-Joseph et al., 2001) to additionally minimize the
    dissimilarity between adjacent leaves, giving a cleaner block structure than plain
    hierarchical clustering alone."""
    features = list(corr.columns)
    # absolute=True (decision 2026-11-09, live_board sub-toggle): dissimilarity 1 - |r|,
    # so strongly NEGATIVELY correlated features also cluster together - the view for
    # spotting redundant features regardless of sign. Default stays 1 - r.
    dist = 1 - (np.abs(corr.values) if absolute else corr.values)
    dist = np.nan_to_num(dist, nan=1.0)
    dist = (dist + dist.T) / 2
    np.fill_diagonal(dist, 0.0)
    condensed = squareform(dist, checks=False)
    Z = linkage(condensed, method="average")
    Z = optimal_leaf_ordering(Z, condensed)
    order = leaves_list(Z)
    return [features[i] for i in order]


def run_clustered_correlation_analysis(df_participants, run_dir, excluded=EXCLUDED_PARTICIPANTS,
                                         subset_names=("all", "MS", "HC")):
    """Second organization of the colored correlation heatmap (decision 2026-10-29):
    same feature set, same domain-colored/bolded labels + legend, and the same
    correlation-value coloring as run_domain_grouped_correlation_analysis, but features
    are ordered by hierarchical-clustering seriation on the correlation matrix itself
    (_order_features_by_clustering) instead of by predefined cognitive domain - so
    correlated blocks of features sit together regardless of which domain they were
    assigned to. Written to correlations/by_cluster/<subset>/."""
    base = df_participants[~df_participants["participant"].isin(excluded)].copy()

    for name in subset_names:
        subset = base[CORRELATION_SUBSETS[name](base)].copy()
        if len(subset) < 5:
            print(f"Skipping clustered correlation subset '{name}': only {len(subset)} participants.")
            continue

        out_dir = os.path.join(run_dir, "correlations", "by_cluster", name)
        os.makedirs(out_dir, exist_ok=True)

        features = _reduced_feature_columns(subset, extra_exclude=DOMAIN_HEATMAP_EXTRA_EXCLUDE)
        corr, pval, annot = compute_correlation_matrix(subset, features)
        ordered_features = _order_features_by_clustering(corr)
        corr = corr.loc[ordered_features, ordered_features]
        annot = annot.loc[ordered_features, ordered_features]
        corr.to_csv(os.path.join(out_dir, "correlation_values.csv"))
        demographics = demographics_text(subset)
        plot_domain_grouped_heatmap(corr, annot, ordered_features,
                                     f"Feature Correlations by Cluster - {name} (N={len(subset)})",
                                     os.path.join(out_dir, "heatmap.png"), demographics=demographics)

        n_sig = plot_significant_scatterplots(subset, ordered_features, corr, pval,
                                               os.path.join(out_dir, "scatterplots"), demographics=demographics)
        print(f"Clustered correlation subset '{name}': N={len(subset)}, {len(ordered_features)} features, "
              f"{n_sig} significant scatterplots.")


# ============================================================
# 8d. MEASURE-TYPE-GROUPED HEATMAP (first organization, decision 2026-11-05)
# ============================================================
# Feature -> measurement modality, distinct from FEATURE_DOMAIN's cognitive-skill
# grouping: this asks "what kind of measurement is this" (a raw eye-movement signal
# property, a visual-search task-performance metric, an external standardized
# neuropsych test, or a demographic/composite variable) rather than "which cognitive
# skill does this tap."
MEASURE_TYPE = {
    # eye-movement / oculomotor - raw gaze-signal properties, independent of task content
    "saccade_latency_ms": "oculomotor",
    "fixation_bcea": "oculomotor",
    "pso_duration_ms": "oculomotor",
    "fixation_duration_ms": "oculomotor",
    "saccade_duration_ms": "oculomotor",
    "pso_bcea": "oculomotor",
    "time_in_relevant_fixations_ms": "oculomotor",
    "dispersions_global_bcea": "oculomotor",
    # visual-search task behavior - derived from how the SDMT search task was performed
    "num_of_searches_per_trial": "task_behavior",
    "revisits_per_trial": "task_behavior",
    "search_distance_per_trial": "task_behavior",
    "symbol_counts_per_trial": "task_behavior",
    "symbols_corr_to_mean": "task_behavior",
    "typicality": "task_behavior",
    "typicality_abs": "task_behavior",
    "trial_in_search_durations_ms": "task_behavior",
    "fixation_counts_per_trial": "task_behavior",
    "first5_last5_slope": "task_behavior",
    "typicality_slope": "task_behavior",
    "typicality_abs_slope": "task_behavior",
    "keyent_memory_pct": "task_behavior",
    "keyent_proximity_pct": "task_behavior",
    "keyent_undershoot_pct": "task_behavior",
    "keyent_overshoot_pct": "task_behavior",
    "keyent_away_pct": "task_behavior",
    "ipi_ms": "task_behavior",
    "time_Ttrial_encode_pre": "task_behavior",
    "time_Ttrial_encode_recheck": "task_behavior",
    "time_Ttrial_encode_post": "task_behavior",
    "time_Ttrial_search": "task_behavior",
    "time_Ttrial_rest": "task_behavior",
    "time_Ttrial_window": "task_behavior",
    # standardized cognitive/neuropsych tests - external validated scores
    "CCMT_Acc_Combined": "cognitive_test",
    "CFMT_Acc_Combined": "cognitive_test",
    "KD_Total": "cognitive_test",
    # demographic / composite - not a performance measure
    "Age_Years": "other",
    "Markov_PC1": "other",
    "Markov_PC2": "other",
    "Markov_PC3": "other",
    "mean_typicality": "other",
    "mean_typicality_abs": "other",
    "calibration_accuracy_deg": "other",
    "calibration_std": "other",
}
MEASURE_TYPE_ORDER = ["oculomotor", "task_behavior", "cognitive_test", "other"]
MEASURE_TYPE_COLORS = {
    "oculomotor": "#2A9D8F",
    "task_behavior": "#E76F51",
    "cognitive_test": "#6A4C93",
    "other": "#767676",
}
MEASURE_TYPE_LABELS = {
    "oculomotor": "Eye-Movement / Oculomotor",
    "task_behavior": "Visual-Search Task Behavior",
    "cognitive_test": "Standardized Cognitive Test",
    "other": "Demographic / Composite",
}


def _order_features_by_measure_type(features):
    """Same bucket-and-concatenate pattern as _order_features_by_domain, keyed by
    MEASURE_TYPE instead of FEATURE_DOMAIN; 'score' always last."""
    buckets = {t: [] for t in MEASURE_TYPE_ORDER}
    score_col = None
    for col in features:
        if col == "score":
            score_col = col
            continue
        t = MEASURE_TYPE.get(_domain_base_name(col))
        if t is None:
            print(f"Warning: '{col}' has no measure-type mapping - defaulting to 'other'. "
                  f"Add it to MEASURE_TYPE if it belongs to a real category.")
            t = "other"
        buckets[t].append(col)

    ordered = [c for t in MEASURE_TYPE_ORDER for c in buckets[t]]
    if score_col is not None:
        ordered.append(score_col)
    return ordered


def plot_measure_type_heatmap(corr, annot, feature_order, title, out_path, demographics=None):
    def color_fn(feat):
        return SCORE_COLOR if feat == "score" else MEASURE_TYPE_COLORS[MEASURE_TYPE.get(_domain_base_name(feat), "other")]

    legend_handles = [Patch(facecolor=MEASURE_TYPE_COLORS[t], label=MEASURE_TYPE_LABELS[t]) for t in MEASURE_TYPE_ORDER]
    legend_handles.append(Patch(facecolor=SCORE_COLOR, label="Score"))
    _draw_colored_correlation_heatmap(corr, annot, feature_order, title, out_path, color_fn,
                                       legend_handles, legend_title="Measure type", demographics=demographics)


def run_measure_type_correlation_analysis(df_participants, run_dir, excluded=EXCLUDED_PARTICIPANTS,
                                            subset_names=("all", "MS", "HC")):
    """First organization (decision 2026-11-05): same reduced feature set as the domain
    and cluster organizations, but grouped/ordered by measurement modality (MEASURE_TYPE)
    instead of cognitive domain - written to correlations/by_measure_type/<subset>/."""
    base = df_participants[~df_participants["participant"].isin(excluded)].copy()

    for name in subset_names:
        subset = base[CORRELATION_SUBSETS[name](base)].copy()
        if len(subset) < 5:
            print(f"Skipping measure-type correlation subset '{name}': only {len(subset)} participants.")
            continue

        out_dir = os.path.join(run_dir, "correlations", "by_measure_type", name)
        os.makedirs(out_dir, exist_ok=True)

        features = _reduced_feature_columns(subset, extra_exclude=DOMAIN_HEATMAP_EXTRA_EXCLUDE)
        ordered_features = _order_features_by_measure_type(features)
        corr, pval, annot = compute_correlation_matrix(subset, ordered_features)
        corr.to_csv(os.path.join(out_dir, "correlation_values.csv"))
        demographics = demographics_text(subset)
        plot_measure_type_heatmap(corr, annot, ordered_features,
                                   f"Feature Correlations by Measure Type - {name} (N={len(subset)})",
                                   os.path.join(out_dir, "heatmap.png"), demographics=demographics)

        n_sig = plot_significant_scatterplots(subset, ordered_features, corr, pval,
                                               os.path.join(out_dir, "scatterplots"), demographics=demographics)
        print(f"Measure-type correlation subset '{name}': N={len(subset)}, {len(ordered_features)} features, "
              f"{n_sig} significant scatterplots.")


# ============================================================
# 8e. IMPORTANCE-ORDERED HEATMAP (third organization, decision 2026-11-05)
# ============================================================
# "Importance" = each feature's mean |r| with every other feature in the set - how
# strongly, on average, a feature is correlated with the rest of the panel. Distinct
# from run_clustered_correlation_analysis's hierarchical-clustering seriation: clustering
# groups locally similar features into blocks with no overall ranking; this gives a
# single most-to-least-correlated ordering instead, colored by tier.
IMPORTANCE_TIER_ORDER = ["high", "medium", "low"]
IMPORTANCE_TIER_COLORS = {
    "high": "#D62828",
    "medium": "#F77F00",
    "low": "#577590",
}
IMPORTANCE_TIER_LABELS = {
    "high": "High importance (top third, mean |r|)",
    "medium": "Medium importance (middle third)",
    "low": "Low importance (bottom third)",
}


def _order_features_by_importance(corr):
    """Ranks every feature except 'score' by mean |r| with all the others (descending);
    'score' is excluded from the ranking itself but still always appended last, bold,
    per the other two organizations' convention. Returns (ordered_features, importance)
    where `importance` is the Series used to derive color tiers."""
    features = [f for f in corr.columns if f != "score"]
    importance = corr.loc[features, features].abs().mean(axis=1).sort_values(ascending=False)
    ordered = list(importance.index)
    if "score" in corr.columns:
        ordered.append("score")
    return ordered, importance


def _importance_tiers(importance):
    n = len(importance)
    third = max(1, round(n / 3))
    tiers = {}
    for i, feat in enumerate(importance.index):
        tiers[feat] = "high" if i < third else "medium" if i < 2 * third else "low"
    return tiers


def plot_importance_ordered_heatmap(corr, annot, feature_order, tiers, title, out_path, demographics=None):
    def color_fn(feat):
        return SCORE_COLOR if feat == "score" else IMPORTANCE_TIER_COLORS[tiers.get(feat, "low")]

    legend_handles = [Patch(facecolor=IMPORTANCE_TIER_COLORS[t], label=IMPORTANCE_TIER_LABELS[t])
                       for t in IMPORTANCE_TIER_ORDER]
    legend_handles.append(Patch(facecolor=SCORE_COLOR, label="Score"))
    _draw_colored_correlation_heatmap(corr, annot, feature_order, title, out_path, color_fn,
                                       legend_handles, legend_title="Importance", demographics=demographics)


def run_importance_correlation_analysis(df_participants, run_dir, excluded=EXCLUDED_PARTICIPANTS,
                                          subset_names=("all", "MS", "HC")):
    """Third organization (decision 2026-11-05): same reduced feature set as the other
    two organizations, ordered by _order_features_by_importance instead of domain/measure
    type/clustering - written to correlations/by_importance/<subset>/, alongside an
    importance_scores.csv of each feature's mean |r|."""
    base = df_participants[~df_participants["participant"].isin(excluded)].copy()

    for name in subset_names:
        subset = base[CORRELATION_SUBSETS[name](base)].copy()
        if len(subset) < 5:
            print(f"Skipping importance correlation subset '{name}': only {len(subset)} participants.")
            continue

        out_dir = os.path.join(run_dir, "correlations", "by_importance", name)
        os.makedirs(out_dir, exist_ok=True)

        features = _reduced_feature_columns(subset, extra_exclude=DOMAIN_HEATMAP_EXTRA_EXCLUDE)
        corr_raw, pval_raw, annot_raw = compute_correlation_matrix(subset, features)
        ordered_features, importance = _order_features_by_importance(corr_raw)
        tiers = _importance_tiers(importance)
        corr = corr_raw.loc[ordered_features, ordered_features]
        annot = annot_raw.loc[ordered_features, ordered_features]
        corr.to_csv(os.path.join(out_dir, "correlation_values.csv"))
        importance.rename("mean_abs_r").to_csv(os.path.join(out_dir, "importance_scores.csv"))
        demographics = demographics_text(subset)
        plot_importance_ordered_heatmap(corr, annot, ordered_features, tiers,
                                         f"Feature Correlations by Importance - {name} (N={len(subset)})",
                                         os.path.join(out_dir, "heatmap.png"), demographics=demographics)

        n_sig = plot_significant_scatterplots(subset, ordered_features, corr_raw, pval_raw,
                                               os.path.join(out_dir, "scatterplots"), demographics=demographics)
        print(f"Importance correlation subset '{name}': N={len(subset)}, {len(ordered_features)} features, "
              f"{n_sig} significant scatterplots.")


# ============================================================
# 8f. CORRELATION HEATMAPS - ONE DRIVER (decision 2026-11-12)
# ============================================================
# correlations/<all|MS|HC>/<reduced|full>/: the three orderings the live board offers
# (cognitive domain, source = measure type, clustered - colored by domain), the
# correlation values, and ONE scatterplots/ folder (the significant pairs are the same
# whatever the ordering). reduced = the board's default set (_reduced_feature_columns +
# DOMAIN_HEATMAP_EXTRA_EXCLUDE: means only, no typicality/unique-counts/global RMS, no
# clinical/dummy columns); full = every feature column (_select_feature_columns).
CORRELATION_FEATURE_SETS = {
    "reduced": lambda df: _reduced_feature_columns(df, extra_exclude=DOMAIN_HEATMAP_EXTRA_EXCLUDE),
    "full": lambda df: _select_feature_columns(df),
}


def run_correlation_heatmaps(df_participants, run_dir, excluded=EXCLUDED_PARTICIPANTS,
                             subset_names=("all", "MS", "HC"), scatter_only_for=None, reliability=None,
                             exclusions=None):
    """scatter_only_for: passed to plot_significant_scatterplots(only_pairs_with=...).
    reliability: the reliability summary table - the "reduced" heatmaps keep only features
    with reliability >= RELIABILITY_THRESHOLD (or none defined: score, tests, demographics),
    decision Noam 2026-12-01; "full" stays unfiltered as the reference. exclusions:
    load_heatmap_exclusions() rows - those participant x column cells are blanked for the
    heatmaps and scatterplots only (pairwise deletion)."""
    base = df_participants[~df_participants["participant"].isin(excluded)].copy()
    base, applied = apply_heatmap_exclusions(base, exclusions)
    drop_unreliable = unreliable_features(reliability)
    os.makedirs(os.path.join(run_dir, "correlations"), exist_ok=True)
    if not applied.empty:
        applied.to_csv(os.path.join(run_dir, "correlations", "applied_heatmap_exclusions.csv"), index=False)
        print(f"Correlations: {len(applied)} cells blanked (source {exclusions.attrs.get('source')})")
    for name in subset_names:
        subset = base[CORRELATION_SUBSETS[name](base)].copy()
        if len(subset) < 5:
            print(f"Skipping correlation subset '{name}': only {len(subset)} participants.")
            continue
        demographics = demographics_text(subset)
        for set_name, select in CORRELATION_FEATURE_SETS.items():
            out_dir = os.path.join(run_dir, "correlations", name, set_name)
            os.makedirs(out_dir, exist_ok=True)
            features = select(subset)
            if set_name == "reduced" and drop_unreliable:
                dropped = [f for f in features if f in drop_unreliable]
                features = [f for f in features if f not in drop_unreliable]
                pd.Series(dropped, name=f"dropped: reliability < {RELIABILITY_THRESHOLD}").to_csv(
                    os.path.join(out_dir, "features_dropped_unreliable.csv"), index=False)
            corr, pval, annot = compute_correlation_matrix(subset, features)
            corr.to_csv(os.path.join(out_dir, "correlation_values.csv"))
            title = f"Feature Correlations ({set_name}) - {name} (N={len(subset)})"

            by_domain = _order_features_by_domain(features)
            plot_domain_grouped_heatmap(corr.loc[by_domain, by_domain], annot.loc[by_domain, by_domain], by_domain,
                                        f"{title}, by cognitive domain",
                                        os.path.join(out_dir, "heatmap_by_domain.png"), demographics=demographics)
            by_source = _order_features_by_measure_type(features)
            plot_measure_type_heatmap(corr.loc[by_source, by_source], annot.loc[by_source, by_source], by_source,
                                      f"{title}, by source",
                                      os.path.join(out_dir, "heatmap_by_source.png"), demographics=demographics)
            by_cluster = _order_features_by_clustering(corr)
            plot_domain_grouped_heatmap(corr.loc[by_cluster, by_cluster], annot.loc[by_cluster, by_cluster], by_cluster,
                                        f"{title}, clustered",
                                        os.path.join(out_dir, "heatmap_by_cluster.png"), demographics=demographics)

            n_sig = plot_significant_scatterplots(subset, features, corr, pval, os.path.join(out_dir, "scatterplots"),
                                                  demographics=demographics, only_pairs_with=scatter_only_for)
            print(f"Correlations {name}/{set_name}: N={len(subset)}, {len(features)} features, "
                  f"{n_sig} significant scatterplots.")


# ============================================================
# 9. GROUP COMPARISON (MS vs HC)
# ============================================================
def plot_group_boxplot_with_ttest(df_participants, feature, ylabel, out_path, demographics=None,
                                    excluded=EXCLUDED_PARTICIPANTS):
    """Dedicated, full-size MS-vs-HC box plot for one feature, with Welch's t-test in the
    title - the same test and number run_group_comparison() already computes for this
    feature (ttest_ind(..., equal_var=False)), just rendered as its own prominent figure
    instead of one quarter of a ranked 2x2 grid (decision 2026-09-29: dropped the
    Mann-Whitney/permutation textbox that used to sit alongside it - that was a second,
    redundant test rather than a presentation choice, and Welch's is the single test this
    pipeline now standardizes on for group comparison)."""
    df = df_participants[~df_participants["participant"].isin(excluded)].copy()
    df["group_2"] = df["group"].replace({"pwMS": "MS"})
    df = df[df["group_2"].isin(["HC", "MS"])]

    ms_vals = df.loc[df["group_2"] == "MS", feature].dropna().to_numpy()
    hc_vals = df.loc[df["group_2"] == "HC", feature].dropna().to_numpy()
    if len(ms_vals) < 5 or len(hc_vals) < 5:
        print(f"Skipping group boxplot for {feature}: not enough data (MS={len(ms_vals)}, HC={len(hc_vals)}).")
        return

    t_stat, p_val = ttest_ind(ms_vals, hc_vals, equal_var=False)

    plt.figure(figsize=(7, 6))
    sns.boxplot(data=df, x="group_2", y=feature, order=["HC", "MS"], hue="group_2",
                palette={"HC": "skyblue", "MS": "lightcoral"}, legend=False)
    sns.stripplot(data=df, x="group_2", y=feature, order=["HC", "MS"], color="black", alpha=0.4, jitter=True)

    plt.title(f"{ylabel}: HC vs MS\nWelch's t-test: t={t_stat:.2f}, p={p_val:.2e}", fontweight="bold")
    plt.ylabel(ylabel)
    plt.xlabel("")
    annotate_demographics(demographics)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Group boxplot saved: {feature} (MS N={len(ms_vals)}, HC N={len(hc_vals)}, "
          f"Welch p={p_val:.2e}) -> {out_path}")


def run_group_comparison(df_participants, run_dir, excluded=EXCLUDED_PARTICIPANTS):
    out_dir = group_t_tests_dir(run_dir)
    os.makedirs(out_dir, exist_ok=True)

    df = df_participants[~df_participants["participant"].isin(excluded)].copy()
    df = df[df["group"].isin(["HC", "MS", "pwMS"])].copy()
    df["group"] = df["group"].replace({"pwMS": "MS"})

    features = _select_feature_columns(df, extra_exclude={"group_MS"})
    print(f"Group comparison: {df['group'].value_counts().to_dict()}")

    results = []
    for feat in features:
        ms_vals = df[df["group"] == "MS"][feat].dropna()
        hc_vals = df[df["group"] == "HC"][feat].dropna()
        if len(ms_vals) < 5 or len(hc_vals) < 5:
            continue
        t_stat, p_val = ttest_ind(ms_vals, hc_vals, equal_var=False)
        results.append({"feature": feat, "MS_mean": ms_vals.mean(), "HC_mean": hc_vals.mean(),
                         "t_stat": t_stat, "p_raw": p_val})

    if not results:
        print("No features had enough data for group comparison.")
        return

    results_df = pd.DataFrame(results)
    _, p_adj, _, _ = multipletests(results_df["p_raw"], alpha=0.05, method="fdr_bh")
    results_df["p_FDR"] = p_adj
    results_df = results_df.sort_values("p_raw").reset_index(drop=True)
    results_df.to_csv(os.path.join(out_dir, "stats.csv"), index=False)

    demographics = demographics_text(df)
    sorted_features = results_df["feature"].tolist()
    plots_per_image = 4
    for img_idx in range(0, len(sorted_features), plots_per_image):
        chunk = sorted_features[img_idx:img_idx + plots_per_image]
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        axes = axes.flatten()
        for i, feat in enumerate(chunk):
            sns.boxplot(data=df, x="group", y=feat, ax=axes[i], hue="group",
                        palette={"MS": "lightcoral", "HC": "skyblue"}, legend=False)
            sns.stripplot(data=df, x="group", y=feat, ax=axes[i], color="black", alpha=0.3, jitter=True)
            p_val = results_df.loc[results_df["feature"] == feat, "p_raw"].values[0]
            p_fdr = results_df.loc[results_df["feature"] == feat, "p_FDR"].values[0]
            rank = img_idx + i + 1
            axes[i].set_title(f"Rank {rank}: {feat}\np_raw={p_val:.3f} | p_FDR={p_fdr:.3f}", fontweight="bold", fontsize=9)
            axes[i].set_xlabel("")
        for j in range(len(chunk), 4):
            fig.delaxes(axes[j])
        plt.suptitle(f"Features ranked {img_idx + 1}-{img_idx + len(chunk)}: MS vs HC", fontsize=14, fontweight="bold", y=1.02)
        annotate_demographics(demographics, on_figure=True)
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, f"plot_ranks_{img_idx + 1}_to_{img_idx + len(chunk)}.png"), dpi=200, bbox_inches="tight")
        plt.close()

    print(f"Group comparison complete: {len(results_df)} features tested, saved to {out_dir}")


# ============================================================
# 10. PCA / PARETO
# ============================================================
def run_pca_pareto(df_participants, run_dir, excluded=EXCLUDED_PARTICIPANTS):
    out_dir = os.path.join(run_dir, "PCA")  # was pca_pareto/ (renamed 2026-11-12)
    os.makedirs(out_dir, exist_ok=True)

    df = df_participants[~df_participants["participant"].isin(excluded)].copy()
    features = _select_feature_columns(df, extra_exclude={"score"})
    if len(features) < 3:
        print("Not enough features for PCA/Pareto analysis.")
        return

    df = df.dropna(subset=features, how="all").reset_index(drop=True)
    df[features] = df[features].fillna(df[features].median())
    if len(df) < 4:
        print("Not enough participants for PCA/Pareto analysis.")
        return

    X_scaled = StandardScaler().fit_transform(df[features].values)
    demographics = demographics_text(df)

    pca_full = PCA().fit(X_scaled)
    var = pca_full.explained_variance_ratio_ * 100
    cum_var = np.cumsum(var)
    plt.figure(figsize=(8, 5))
    plt.bar(range(1, len(var) + 1), var, alpha=0.6, color="blue", label="Individual Variance")
    plt.plot(range(1, len(var) + 1), cum_var, marker="o", color="red", label="Cumulative Variance")
    plt.title("Scree / Elbow Plot of Explained Variance", weight="bold")
    plt.xlabel("Principal Component")
    plt.ylabel("Explained Variance (%)")
    plt.ylim(0, 105)
    plt.grid(True, alpha=0.3)
    plt.legend()
    annotate_demographics(demographics)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "elbow.png"), dpi=150, bbox_inches="tight")
    plt.close()

    n_components = min(3, len(features), len(df) - 1)
    pca = PCA(n_components=n_components)
    X_pca = pca.fit_transform(X_scaled)

    for i in range(n_components):
        plt.figure(figsize=(10, 6))
        weights = pca.components_[i]
        colors = ["red" if w > 0 else "blue" for w in weights]
        plt.bar(features, weights, color=colors)
        plt.title(f"PC{i + 1} Weights ({pca.explained_variance_ratio_[i] * 100:.1f}% Var)", fontsize=13, weight="bold")
        plt.axhline(0, color="black", linewidth=1)
        plt.grid(axis="y", alpha=0.3)
        plt.xticks(rotation=90, fontsize=7)
        annotate_demographics(demographics)
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, f"weights_PC{i + 1}.png"), dpi=150, bbox_inches="tight")
        plt.close()

    # Genuine components x features weights heatmap (alongside the per-component bar
    # charts above), same idea as markov_analyzer.py's _plot_pca_weights but over the
    # feature table directly rather than reshaped into a transition-matrix grid.
    weights_matrix = pca.components_  # shape (n_components, n_features)
    plt.figure(figsize=(max(10, 0.4 * len(features)), 1.2 * n_components + 2))
    max_abs = np.abs(weights_matrix).max()
    sns.heatmap(weights_matrix, cmap="RdBu", center=0, vmin=-max_abs, vmax=max_abs,
                xticklabels=features, yticklabels=[f"PC{i + 1}" for i in range(n_components)],
                annot=True, fmt=".2f", cbar_kws={"label": "PCA weight"})
    plt.title("PCA Weights Heatmap (components x features)", fontsize=13, weight="bold")
    plt.xticks(rotation=90, fontsize=7)
    plt.yticks(rotation=0)
    annotate_demographics(demographics, on_figure=True)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "weights_heatmap.png"), dpi=150, bbox_inches="tight")
    plt.close()

    if n_components >= 2 and "score" in df.columns:
        pairs = [(0, 1)] if n_components == 2 else [(0, 1), (0, 2), (1, 2)]
        _, axes = plt.subplots(1, len(pairs), figsize=(7 * len(pairs), 6))
        axes = np.atleast_1d(axes)
        var_pct = pca.explained_variance_ratio_ * 100
        scores = df["score"]
        scatter = None

        for idx, (x_idx, y_idx) in enumerate(pairs):
            ax = axes[idx]
            scatter = ax.scatter(X_pca[:, x_idx], X_pca[:, y_idx], c=scores, cmap="viridis",
                                  alpha=0.8, edgecolors="k", s=50)
            ax.set_xlabel(f"PC{x_idx + 1} ({var_pct[x_idx]:.1f}%)")
            ax.set_ylabel(f"PC{y_idx + 1} ({var_pct[y_idx]:.1f}%)")
            ax.set_title(f"PC{x_idx + 1} vs PC{y_idx + 1}")
            ax.grid(True, alpha=0.3)

            pts = X_pca[:, [x_idx, y_idx]]
            if len(pts) >= 3:
                hull = ConvexHull(pts)
                for simplex in hull.simplices:
                    ax.plot(pts[simplex, 0], pts[simplex, 1], "r--", linewidth=2)
                for v_idx in hull.vertices:
                    p_name = df.iloc[v_idx]["participant"]
                    ax.scatter(pts[v_idx, 0], pts[v_idx, 1], c="red", s=100, marker="*", zorder=10)
                    ax.annotate(p_name, (pts[v_idx, 0], pts[v_idx, 1]), xytext=(5, 5),
                                textcoords="offset points", fontsize=8, color="darkred")

        cbar = plt.colorbar(scatter, ax=list(axes), orientation="horizontal", fraction=0.05, pad=0.15)
        cbar.set_label("Mean Participant Score")
        plt.suptitle("PCA Scatters & Convex Hulls", fontsize=16, weight="bold", y=1.05)
        annotate_demographics(demographics, on_figure=True)
        plt.savefig(os.path.join(out_dir, "hulls.png"), dpi=150, bbox_inches="tight")
        plt.close()

    print(f"PCA/Pareto analysis complete, saved to {out_dir}")


# ============================================================
# 11. PARTIAL CORRELATIONS
# ============================================================
def run_partial_correlations(df_participants, run_dir, excluded=EXCLUDED_PARTICIPANTS,
                              var_x="mean_typicality", var_y="score", alpha=0.05):
    out_dir = os.path.join(run_dir, "partial_correlation")
    os.makedirs(out_dir, exist_ok=True)

    df = df_participants[~df_participants["participant"].isin(excluded)].copy()
    features = _select_feature_columns(df)
    df_clean = df.replace([np.inf, -np.inf], np.nan).dropna(subset=[var_y])
    df_clean[features] = df_clean[features].fillna(df_clean[features].median())

    # (a) orthogonal predictor couples
    sig_with_score = {}
    for feat in features:
        if feat == var_y or df_clean[feat].std() == 0:
            continue
        r, p = pearsonr(df_clean[feat], df_clean[var_y])
        if p < alpha:
            sig_with_score[feat] = {"r": r, "p": p}

    couples = []
    for feat1, feat2 in combinations(sig_with_score.keys(), 2):
        r_inter, p_inter = pearsonr(df_clean[feat1], df_clean[feat2])
        if p_inter >= alpha:
            couples.append({
                "feat1": feat1, "feat2": feat2,
                "feat1_r": sig_with_score[feat1]["r"], "feat2_r": sig_with_score[feat2]["r"],
                "inter_r": r_inter, "inter_p": p_inter,
                "combined_power": abs(sig_with_score[feat1]["r"]) + abs(sig_with_score[feat2]["r"]),
            })
    couples_df = pd.DataFrame(couples)
    if not couples_df.empty:
        couples_df = couples_df.sort_values("combined_power", ascending=False)
    couples_df.to_csv(os.path.join(out_dir, "orthogonal_couples.csv"), index=False)
    print(f"Partial correlation: {len(sig_with_score)} features correlated with {var_y}, {len(couples)} orthogonal couples.")

    # (b) iterative single-covariate partial correlation of var_x vs var_y
    if var_x not in df_clean.columns:
        print(f"'{var_x}' not found, skipping iterative partial correlation plot.")
        return

    base_df = df_clean.dropna(subset=[var_x, var_y])
    if len(base_df) < 4:
        print("Not enough data for iterative partial correlation.")
        return
    base_r, _ = pearsonr(base_df[var_x], base_df[var_y])

    results = []
    for cov_col, cov_label in PARTIAL_CORR_COVARIATES.items():
        if cov_col not in df_clean.columns:
            continue
        temp_df = df_clean.dropna(subset=[var_x, var_y, cov_col])
        if len(temp_df) <= 2:
            continue
        const = sm.add_constant(temp_df[cov_col])
        res_x = sm.OLS(temp_df[var_x], const).fit().resid
        res_y = sm.OLS(temp_df[var_y], const).fit().resid
        partial_r, partial_p = pearsonr(res_x, res_y)
        results.append({"Controlled Feature": cov_label, "Partial_r": partial_r, "p_value": partial_p})

    if not results:
        print("No covariates available for iterative partial correlation.")
        return

    df_results = pd.DataFrame(results).sort_values("Partial_r", ascending=True)
    colors = ["#313695" if abs(r) >= abs(base_r) else "#74add1" for r in df_results["Partial_r"]]

    plt.figure(figsize=(12, 7))
    sns.barplot(data=df_results, x="Partial_r", y="Controlled Feature", hue="Controlled Feature",
                palette=colors, legend=False, edgecolor="black", linewidth=1.5)
    plt.axvline(base_r, color="#a50026", linestyle="--", linewidth=3, zorder=0)
    plt.text(base_r + (0.01 if base_r > 0 else -0.01), -0.5,
             f"Baseline (uncontrolled)\nr = {base_r:.3f}", color="#a50026", fontsize=12, fontweight="bold", va="center")

    for i, row in enumerate(df_results.itertuples()):
        stars = "***" if row.p_value < 0.001 else "**" if row.p_value < 0.01 else "*" if row.p_value < 0.05 else "ns"
        align = "left" if row.Partial_r > 0 else "right"
        offset = 0.01 if row.Partial_r > 0 else -0.01
        plt.text(row.Partial_r + offset, i, f" r = {row.Partial_r:.2f} ({stars})",
                  color="black", fontsize=11, fontweight="bold", va="center", ha=align)

    plt.title(f"Effect of individual features on the\n{var_x} vs {var_y} correlation", fontsize=16, fontweight="bold")
    plt.xlabel("Partial Pearson Correlation (r)", fontsize=13, fontweight="bold")
    plt.ylabel("Feature Controlled For", fontsize=13, fontweight="bold")
    xlim = plt.xlim()
    plt.xlim(xlim[0] - 0.1, xlim[1] + 0.1)
    annotate_demographics(demographics_text(base_df))
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "iterative_partial_corr.png"), dpi=200, bbox_inches="tight")
    plt.close()

    print(f"Iterative partial correlation complete, saved to {out_dir}")


# ============================================================
# 12. MERGE MARKOV'S PC1-3 SCORES INTO df_participants
# ============================================================
def markov_feature_pca_dir(annotation_method, markov_output_base_path=None):
    """The Markov variant whose PC1-3 are features (decision Noam 2026-12-01): digits only
    (no ENTER/EXIT, only_1_to_9=True), matrices normalized by number of transitions -
    <markov>/wo_exit_enter/n_transitions/pca. Was w_exit_enter/n_transitions (2026-11-12)."""
    from markov_core import AnalysisConfig
    return AnalysisConfig(
        with_repeats=False, only_1_to_9=True, use_mean_matrix=True, from_scratch=False,
        annotation_method=annotation_method, matrix_type="normalized_by_n_transitions",
        output_base_path=markov_output_base_path or pipeline_config.preliminary_results_dir(annotation_method)
    ).plot_output_path


def merge_markov_pca_scores(df_participants, annotation_method, markov_output_base_path=None, n_components=3,
                            pca_dir=None):
    """Merges Markov's per-participant PC1..PC{n_components} scores (mean-matrix mode -
    one row per participant, since use_mean_matrix=True means each participant
    contributes exactly one vector, decision 2026-09-27) into df_participants, so they
    become correlatable "features" in run_correlation_analysis' heatmap. Restricted to
    the first n_components deliberately - the saved CSV can have up to 20 PCs
    (PCA's max_comps), and only PC1-3 are the ones actually inspected/plotted
    elsewhere; merging all of them would flood the heatmap with noise components.
    Prefixed "Markov_PC{i}" so there's no ambiguity with any future feature-pipeline-
    native PCA. No-op (prints a warning, returns df unchanged) if the file doesn't
    exist yet - most likely because Markov's mean-matrix run hasn't been done for this
    base path yet. pca_dir: the Markov variant's analyzer output folder
    (AnalysisConfig.plot_output_path); None -> w_exit_enter/probabilities under
    markov_output_base_path."""
    if pca_dir is None:
        from markov_core import AnalysisConfig
        if markov_output_base_path is None:
            markov_output_base_path = pipeline_config.preliminary_results_dir(annotation_method)
        pca_dir = AnalysisConfig(with_repeats=False, only_1_to_9=False, use_mean_matrix=True, from_scratch=False,
                                 annotation_method=annotation_method,
                                 output_base_path=markov_output_base_path).plot_output_path
    pca_csv = os.path.join(pca_dir, "separation", "pca_scores_and_features.csv")
    try:
        df_pca = pd.read_csv(pca_csv)
    except Exception as e:
        print(f"Warning: could not load Markov PCA scores from {pca_csv}: {e}")
        return df_participants

    pc_cols = [f"PC{i}" for i in range(1, n_components + 1) if f"PC{i}" in df_pca.columns]
    if not pc_cols:
        print(f"Warning: no PC1..PC{n_components} columns found in {pca_csv}")
        return df_participants

    rename_map = {c: f"Markov_{c}" for c in pc_cols}
    df_pca_small = df_pca[["Participant"] + pc_cols].rename(columns={"Participant": "participant", **rename_map})
    merged = df_participants.merge(df_pca_small, on="participant", how="left")
    n_matched = merged[list(rename_map.values())[0]].notna().sum()
    print(f"Merged Markov {list(rename_map.values())} into df_participants "
          f"({n_matched}/{len(merged)} participants matched).")
    return merged


def compute_exclusion_summary(participants_dict, valid_participants, exclusions):
    """Same 3-way categorization as markov_loader.DataManager.compute_exclusion_summary
    (hardcoded/technical/panel_count), so feature analysis contributes its own row to
    the same shared cross-stage table (decision 2026-09-27). participants_dict must be
    the FULL discovered dict (not whitelist-filtered), so a small test run doesn't
    misreport the untouched rest of the population as "excluded". Feature analysis has
    no whole-participant min-panel-count filter (unlike Markov's <4-panel exclusion): its
    minimum (MIN_PANELS_PER_FEATURE, decision 2026-11-29) is applied per feature, blanking
    only that feature, so n_excluded_panel_count is always 0 here."""
    from exclusion_policy import load_manually_excluded_participants, DEFAULT_TOBII_SUCKS_XLSX

    manual = load_manually_excluded_participants()
    valid_names = {p.name for p in valid_participants}
    reasons_by_name = {}
    for e in exclusions:
        reasons_by_name.setdefault(e["participant"], []).append(str(e.get("reason") or ""))

    try:
        demo = pd.read_excel(DEFAULT_TOBII_SUCKS_XLSX)[["Patient_ID", "Gender"]]
        gender_map = demo.set_index("Patient_ID")["Gender"].astype(str).str.strip().str.upper().str[:1].to_dict()
    except Exception:
        gender_map = {}

    n_included = n_hardcoded = n_technical = 0
    n_hc = n_ms = n_female = n_male = 0
    for group, names in participants_dict.items():
        for name in names:
            if name in manual:
                n_hardcoded += 1
                continue
            if name in valid_names:
                n_included += 1
                n_hc += group == "HC"
                n_ms += group != "HC"
                gender = gender_map.get(name, "")
                n_female += gender == "F"
                n_male += gender == "M"
            elif "manually_excluded" in " ".join(reasons_by_name.get(name, [])):
                n_hardcoded += 1
            else:
                n_technical += 1

    return {
        "n_total_eligible": n_included + n_technical + n_hardcoded,
        "n_included": n_included,
        "n_excluded_technical": n_technical,
        "n_excluded_panel_count": 0,
        "n_excluded_hardcoded": n_hardcoded,
        "n_hc": n_hc, "n_ms": n_ms, "n_female": n_female, "n_male": n_male,
    }


# ============================================================
# 13. MAIN DRIVER
# ============================================================
def main(annotation_method="threshold_based", date_str=None, run_dir=None, markov_output_base_path=None,
         scores_csv_path=None, participant_whitelist=None, exclusion_summary_path=None):
    """date_str: which Stage 1 date-folder to read annotated CSVs from (None auto-
    resolves to the most recent existing one - see pipeline_config.load_annotated_csv).
    run_dir: override where this run's own output goes (None uses the normal
    feature_analysis_base_dir/resolve_run_dir default) - e.g. a consolidated
    same-day-as-Markov folder (pipeline_config.consolidated_results_dir).
    markov_output_base_path: where merge_markov_pca_scores looks for Markov's PCA
    output (None uses Markov's own default location for annotation_method).
    participant_whitelist: restrict to just these participant names (None runs the
    full population as usual) - e.g. for a small end-to-end smoke test before
    committing to a full run. exclusion_summary_path: where the shared cross-stage
    exclusion summary CSV lives (None uses the old global default - see
    pipeline_config.append_exclusion_summary_row)."""
    if run_dir is None:
        base_dir = pipeline_config.feature_analysis_base_dir(annotation_method)
        run_dir = resolve_run_dir(MODE, base_dir=base_dir, load_date=LOAD_DATE)
    else:
        # resolve_run_dir creates its own dir as a side effect - an explicitly-passed
        # run_dir (e.g. a consolidated same-day folder) needs the same treatment here.
        os.makedirs(run_dir, exist_ok=True)
    print(f"Run directory: {run_dir} (mode={MODE}, annotation_method={annotation_method})")

    if scores_csv_path is None:
        scores_csv_path = SCORES_CSV

    if MODE == "compute":
        full_participants_dict = discover_participants()
        # Scores are extracted for the FULL population regardless of any whitelist
        # (cheap - a filename scan, not the expensive trial-manager build below) so a
        # small test run never overwrites the shared scores CSV with a partial table.
        save_scores_table(full_participants_dict, out_path=scores_csv_path)
        participants_dict = full_participants_dict
        if participant_whitelist is not None:
            participants_dict = {g: [n for n in names if n in participant_whitelist]
                                  for g, names in participants_dict.items()}
            print(f"Restricted to whitelist: {participants_dict}")
        participants = load_scores(participants_dict, scores_csv=scores_csv_path)
        participants, exclusions = build_trial_managers(participants, annotation_method=annotation_method,
                                                          date_str=date_str)
        save_exclusion_log(exclusions, run_dir)

        # Contributes this stage's own row to the same shared cross-stage exclusion
        # summary table Markov writes to - skipped under a whitelist for the same
        # reason Markov's own summary is (the untouched rest of the population would
        # misreport as "excluded").
        if participant_whitelist is None:
            summary_stats = compute_exclusion_summary(full_participants_dict, participants, exclusions)
            pipeline_config.append_exclusion_summary_row(
                "Feature Analysis", annotation_method, summary_stats, out_path=exclusion_summary_path)

        df_trials = extract_trial_table(participants)
        df_panels = build_panel_table(df_trials, participants)
        df_panels = compute_panel_slopes(df_trials, df_panels)
        df_trials = compute_typicality(df_trials)
        df_panels = compute_typicality_slope(df_trials, df_panels)
        df_panels = compute_typicality_slope(df_trials, df_panels, value_col="typicality_abs")

        # Per-fixation BCEA is saved as its own table FIRST, and the panel/participant
        # fixation_bcea features are aggregated from that saved table (decision
        # 2026-11-10), so the raw values behind those features are always on disk.
        df_bcea = build_fixation_bcea_table(participants)
        save_fixation_bcea_table(df_bcea, run_dir)
        panel_dispersion_df = compute_fixation_dispersion_by_panel(participants, df_bcea=df_bcea)
        df_panels = df_panels.merge(panel_dispersion_df, on=["participant", "panel"], how="left")

        df_participants = build_participant_table(df_trials, df_panels, participants)
        dispersion_df = compute_whole_panel_dispersion(participants, df_bcea=df_bcea)
        df_participants = df_participants.merge(dispersion_df, on="participant", how="left")

        # IPI (decision 2026-11-29): same raw-table-first pattern as fixation BCEA above.
        df_ipi = build_ipi_table(participants)
        save_ipi_table(df_ipi, run_dir)
        panel_ipi_df = compute_ipi_by_panel(participants, df_ipi=df_ipi)
        df_panels = df_panels.merge(panel_ipi_df, on=["participant", "panel"], how="left")
        whole_ipi_df = compute_whole_ipi(participants, df_ipi=df_ipi)
        df_participants = df_participants.merge(whole_ipi_df, on="participant", how="left")

        # Calibration accuracy/std (decision 2026-11-29): participant-level only.
        df_participants = df_participants.merge(compute_calibration_features(participants),
                                                  on="participant", how="left")

        # Key-entry strategy (decision 2026-11-11): trial table saved first, participant
        # features derived from it - computed fresh from this run's TrialManagers.
        df_keyent = build_and_save_key_entry_table(participants, run_dir)
        df_participants = merge_key_entry_strategy(df_participants, df_keyent)

        # Saccade latency is NOT recomputed per run (decision 2026-11-11): the most
        # current standalone table is copied into this run folder and used from there.
        # (Per-run recomputation: saccade_latency_analysis.main(run_dir=run_dir, ...).)
        saccade_csv = copy_saccade_latency_table(run_dir)
        df_participants = merge_saccade_latency(df_participants, saccade_csv)
        df_participants = merge_pso_duration(df_participants, annotation_method, date_str=date_str, run_dir=run_dir)
        df_durations = build_and_save_event_durations(annotation_method, run_dir, date_str=date_str)
        df_participants = merge_event_durations(df_participants, df_durations)
        df_panels, df_participants = merge_pso_bcea(df_panels, df_participants, annotation_method, date_str=date_str,
                                                    run_dir=run_dir)
        df_panels, df_participants = merge_symbols_corr_to_mean(df_trials, df_panels, df_participants)
        # SDMT time budget (decision 2026-11-29): raw tables saved first, features derived.
        _, tb_panels = build_time_budget_tables(participants, df_panels, run_dir)
        df_panels, df_participants = merge_time_budget(df_panels, df_participants, tb_panels)
        # CV features (decision Noam 2026-12-01): from the raw tables saved above.
        df_panels, df_participants, _ = add_cv_features(
            df_panels, df_participants, df_trials, [run_dir],
            time_budget_csvs=(time_budget_trials_path(run_dir), time_budget_panels_path(run_dir)),
            saccade_csv=saccade_csv)
        df_participants = merge_ido_table(df_participants)
        copy_demographics_table(run_dir)
        df_participants = add_encoded_demographics(df_participants)
        df_participants = merge_markov_pca_scores(
            df_participants, annotation_method,
            pca_dir=markov_feature_pca_dir(annotation_method, markov_output_base_path))

        save_tables(df_trials, df_panels, df_participants, run_dir)
    else:
        df_trials, df_panels, df_participants = load_tables(run_dir)

    markov_panel_csv = os.path.join(markov_feature_pca_dir(annotation_method, markov_output_base_path),
                                    "panel_projection", "panel_projection_scores.csv")
    reliability = load_reliability_summary(run_dir)
    if RUN_RELIABILITY:
        reliability = compute_reliability_summary(
            df_trials, df_panels, df_participants, [run_dir], reliability_dir(run_dir),
            time_budget_csvs=(time_budget_trials_path(run_dir), time_budget_panels_path(run_dir)),
            saccade_csv=saccade_latency_csv_path(run_dir), markov_panel_csv=markov_panel_csv)
        run_trial_reliability(df_trials, run_dir, df_participants=df_participants)
        run_panel_reliability(df_panels, run_dir, df_participants=df_participants)
        run_saccade_latency_reliability(run_dir, df_participants=df_participants)
        run_pso_duration_reliability(annotation_method, run_dir, date_str=date_str, df_participants=df_participants)
        run_fixation_bcea_reliability(run_dir, df_participants=df_participants)
        run_event_duration_reliability(run_dir, df_participants=df_participants)
    if RUN_CORRELATIONS:
        # correlations/<all|MS|HC>/<reduced|full>/heatmap_by_<domain|source|cluster>.png -
        # the live board's three orderings (decision 2026-11-12; importance ordering off).
        # reduced set: reliable features only; heatmap exclusions blanked (decision 2026-12-01)
        run_correlation_heatmaps(df_participants, run_dir, reliability=reliability,
                                 exclusions=load_heatmap_exclusions())
    if RUN_GROUP_COMPARISON:
        run_group_comparison(df_participants, run_dir)
        # Dedicated boxplot+t-test for the 3 "signal-level" features (decision
        # 2026-09-28) - these already appear in run_group_comparison's generic ranked
        # grid too, but buried among every other feature; this gives each its own
        # prominent plot, matching the demographics/N convention used everywhere else.
        signal_out_dir = os.path.join(group_t_tests_dir(run_dir), "boxplots")
        os.makedirs(signal_out_dir, exist_ok=True)
        demographics = demographics_text(df_participants[~df_participants["participant"].isin(EXCLUDED_PARTICIPANTS)])
        for feature, ylabel in [
            ("pso_duration_ms_mean", "PSO Duration (ms)"),
            ("fixation_duration_ms_mean", "Fixation Duration (ms)"),
            ("saccade_duration_ms_mean", "Saccade Duration (ms)"),
            ("fixation_bcea_mean", "Individual-Fixation BCEA"),
            ("saccade_latency_ms_mean", "Saccade Latency (ms)"),
        ]:
            if feature in df_participants.columns:
                plot_group_boxplot_with_ttest(df_participants, feature, ylabel,
                                               os.path.join(signal_out_dir, f"{feature}_boxplot.png"),
                                               demographics=demographics)
            else:
                print(f"Skipping group boxplot for {feature}: column not found in df_participants.")
        # #symbols_corr_to_mean is a regular feature now - no separate diagnostics folder
        # (decision 2026-11-12); it is tested in the ranked grid above like every feature.
        # run_symbols_corr_to_mean_diagnostics(df_trials, df_panels, df_participants, run_dir)
    if RUN_KEY_ENTRY_STRATEGY:
        run_key_entry_strategy_analysis(df_participants, run_dir)
    if RUN_SYMBOL_COUNT_STABILITY:
        # Reads this run's just-saved tables (circular import otherwise - it imports us).
        import symbol_count_stability
        symbol_count_stability.main(tables_dir=tables_dir(run_dir),
                                    out_dir=sibling_analysis_dir(run_dir, "symbol_count_over_panels"))
    if RUN_PCA:
        # Feature PCA, 3 versions (decision Noam 2026-12-01) - replaces run_pca_pareto. The
        # feature selection saved from the live board of this run (if any) overrides the
        # default redundancy drop.
        import feature_pca
        board_root = os.path.join(os.path.dirname(os.path.dirname(os.path.normpath(run_dir))), "live_board")
        feature_pca.run_feature_pca(df_participants, os.path.join(run_dir, "PCA"), reliability=reliability,
                                    exclusions=load_heatmap_exclusions(),
                                    sel_path=feature_pca.selection_path(board_root))
    if RUN_PARTIAL_CORR:
        run_partial_correlations(df_participants, run_dir)

    print("Pipeline complete.")


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1:
        if sys.argv[1] not in pipeline_config.ANNOTATION_METHODS:
            print(f"usage: python feature_pipeline.py [{'|'.join(pipeline_config.ANNOTATION_METHODS)}]")
            sys.exit(1)
        main(sys.argv[1])
    else:
        main()
