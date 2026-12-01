"""
Phase B, Sections 1-2: feature preparation, reliability and redundancy (Noam, 2026-11-29).

Two versions of everything (decision Noam 2026-11-17):
  age_adjusted      - in HC only, fit feature ~ Age; every participant = residual / HC
                      residual SD ("deviation from a healthy person of the same age").
                      Participants without an age are out of this version only.
  no_age_adjustment - z relative to the HC mean and SD. Everyone is in.

Inputs (existing; no feature is recomputed):
  12_11_26 features/csvs: participant_features.csv (participant values of every existing
    feature, used as they are - decision 2026-11-29), panel_features.csv and
    trial_features.csv (panel values for split-half reliability), event_durations.csv
    (panel means / CVs of fixation and saccade durations)
  sdmt_decomposition_16_11_26/gaze_partition/: panel_time_partition.csv (time_Ttrial_*,
    panels excluded by the 30 % missed-target rule blanked for these features only),
    trial_time_partition.csv (per-trial encode for the CV)
  live_board/cache/reliability_{pso_duration,saccade_latency}.json - the pipeline's
    existing per-event split-half for the two features with no saved panel values.
New computations (statistics the report needs): log transforms, age models, z-scores,
CVs of time features (MacDonald, Nyberg & Backman 2006), Spearman-Brown corrected
split-half (existing feature_pipeline.calculate_reliability for the point estimate; a
vectorised copy of the same definition for the 2000-resample bootstrap CI), redundancy.

Decisions (Noam): hard-coded EXCLUDED_PARTICIPANTS removed (2026-11-29, N = 132);
typicality and typicality slope descriptive only (missingness depends on trial count,
i.e. on S); dispersions_global_bcea kept as it is, axis Motor; time_Ttrial_search/rest
are outcome parts, never predictors; symbol_counts and encode recheck/post = Memory+IP;
longer PSO = worse; no p0/p_ge2; no RMS, no unique_counts, no absolute typicality;
saccade latency is in seconds (renamed).
"""
import json
import os
import sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import skew
from scipy.cluster.hierarchy import linkage, leaves_list
from scipy.spatial.distance import squareform

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
import pipeline_config  # noqa: E402

_DIRECT_MOUNT = "/Volumes/Noam_M"
if os.path.isdir(os.path.join(_DIRECT_MOUNT, "Results", "Behavior", "processing_results")):
    pipeline_config.noam_m_root = lambda: _DIRECT_MOUNT

import feature_pipeline as fp  # noqa: E402

# ---------------------------------------------------------------- config
GROUP = "group"
GROUP_ORDER = ["HC", "MS"]
MODES = ["age_adjusted", "no_age_adjustment"]
RANDOM_SEED = 20261129
N_BOOT = 2000
N_SPLITS_BOOT = 200        # random panel splits per bootstrap resample
REL_RETAIN, REL_CAUTION = 0.70, 0.50     # Nunnally & Bernstein (1994)
REDUNDANCY_R = 0.85
SKEW_LOG = 1.0
# Redundancy tie (decision Noam 2026-11-29): in the fixations / symbols / search distance /
# revisits cluster the reliabilities tie within .02, so the kept feature is chosen by
# interpretability - symbols per trial (Memory+IP, the core search-efficiency measure and
# the most central member) - and the same one is kept in both reports.
REDUNDANCY_KEEP = {"symbol_counts_per_trial_mean"}
OUTLIER_Z = 4.0
ROOT = os.path.join(pipeline_config.noam_m_root(), "12_11_26")
CSV_DIR = os.path.join(ROOT, "analysis_results", "features", "csvs")
CACHE_DIR = os.path.join(ROOT, "live_board", "cache")
BASE = os.path.join(ROOT, "analysis_results", "sdmt_decomposition_16_11_26")
PART_DIR = os.path.join(BASE, "gaze_partition")
OUT_DIR = os.path.join(BASE, "phase_B_29_11_26")

# Okabe-Ito based colour-blind-safe hues for Noam's domain colours
DOMAIN_COLORS = {"Motor": "#E8C800", "Motor+Memory": "#E69F00", "Memory": "#D55E00",
                 "Memory+IP": "#CC79A7", "IP": "#0072B2", "IP+Motor": "#009E73",
                 "Motor+Memory+IP": "#8B5A2B", "Other": "#999999"}

# name: participant column (after renaming); domain; orient (+1 keep, -1 flip so higher =
# worse); kind (log candidates: duration / dispersion); role: pca = candidate for PCA and
# axes, anchor = external anchor (axis item, not in PCA), descriptive, outcome;
# axis = primary axis (sensitivity axis in axis_alt); panel = panel-level source key
FEATURES = [
    dict(name="dispersions_global_bcea_mean", domain="IP+Motor", orient=1, kind="dispersion", role="pca",
         axis="Motor", axis_alt="Processing", panel=("panel_features", "dispersions_global_bcea_mean")),
    dict(name="fixation_bcea_mean", domain="Motor", orient=1, kind="dispersion", role="pca", axis="Motor",
         panel=("panel_features", "fixation_bcea_mean")),
    dict(name="pso_bcea_mean", domain="Motor", orient=1, kind="dispersion", role="pca", axis="Motor",
         panel=("panel_features", "pso_bcea_mean")),
    dict(name="pso_duration_ms_mean", domain="Motor", orient=1, kind="duration", role="pca", axis="Motor",
         panel=("cache", "pso_duration")),
    dict(name="saccade_duration_ms_mean", domain="Motor", orient=1, kind="duration", role="pca", axis="Motor",
         panel=("events", "saccade")),
    dict(name="fixation_duration_ms_mean", domain="IP+Motor", orient=1, kind="duration", role="pca",
         axis="Processing", axis_alt="Motor", panel=("events", "fixation")),
    dict(name="fixation_counts_per_trial_mean", domain="Motor+Memory+IP", orient=1, kind="count", role="pca",
         axis=None, panel=("panel_features", "fixation_counts_per_trial_mean")),
    dict(name="symbol_counts_per_trial_mean", domain="Memory+IP", orient=1, kind="count", role="pca",
         axis=None, panel=("panel_features", "symbol_counts_per_trial_mean")),
    dict(name="revisits_per_trial_mean", domain="Memory", orient=1, kind="count", role="pca", axis="Memory",
         panel=("panel_features", "revisits_per_trial_mean")),
    dict(name="num_of_searches_per_trial_mean", domain="Memory", orient=1, kind="count", role="pca",
         axis="Memory", panel=("panel_features", "num_of_searches_per_trial_mean")),
    dict(name="search_distance_per_trial_mean", domain="Motor+Memory", orient=1, kind="count", role="pca",
         axis="Memory", axis_alt="Motor", panel=("panel_features", "search_distance_per_trial_mean")),
    dict(name="first5_last5_slope_mean", domain="Memory", orient=1, kind="slope", role="pca", axis=None,
         panel=("panel_features", "first5_last5_slope")),
    dict(name="time_Ttrial_encode_pre_mean", domain="IP", orient=1, kind="duration", role="pca",
         axis="Processing", panel=("time", "time_Ttrial_encode_pre")),
    dict(name="time_Ttrial_encode_recheck_mean", domain="Memory+IP", orient=1, kind="duration", role="pca",
         axis=None, panel=("time", "time_Ttrial_encode_recheck")),
    dict(name="time_Ttrial_encode_post_mean", domain="Memory+IP", orient=1, kind="duration", role="pca",
         axis=None, panel=("time", "time_Ttrial_encode_post")),
    # intra-individual variability (CV within panel, then mean across panels) - the
    # "with CV" PCA version only (sensitivity analysis)
    dict(name="time_Ttrial_encode_pre_cv", domain="IP", orient=1, kind="ratio", role="cv", axis=None,
         panel=("cv", "encode_pre")),
    dict(name="fixation_duration_ms_cv", domain="IP+Motor", orient=1, kind="ratio", role="cv", axis=None,
         panel=("cv", "fixation")),
    dict(name="saccade_duration_ms_cv", domain="Motor", orient=1, kind="ratio", role="cv", axis=None,
         panel=("cv", "saccade")),
    # anchors: axis items, used to name PCs, never in the PCA
    dict(name="saccade_latency_s_mean", domain="Motor", orient=1, kind="duration", role="anchor", axis="Motor",
         panel=("cache", "saccade_latency")),
    dict(name="KD_Total", domain="IP+Motor", orient=1, kind="duration", role="anchor", axis="Processing",
         panel=None),
    dict(name="CCMT_Acc_Combined", domain="Memory", orient=-1, kind="accuracy", role="anchor", axis="Memory",
         panel=None),
    dict(name="CFMT_Acc_Combined", domain="Memory", orient=-1, kind="accuracy", role="anchor", axis="Memory",
         panel=None),
    # descriptive only
    dict(name="mean_typicality", domain="Memory", orient=1, kind="count", role="descriptive", axis=None,
         panel=("typicality", "typicality")),
    dict(name="typicality_slope_mean", domain="Memory", orient=1, kind="slope", role="descriptive", axis=None,
         panel=("panel_features", "typicality_slope")),
    dict(name="symbols_corr_to_mean_mean", domain="Memory", orient=-1, kind="corr", role="descriptive",
         axis=None, panel=("panel_features", "symbols_corr_to_mean")),
    # outcome parts (never predictors)
    dict(name="time_Ttrial_search_mean", domain="Motor+Memory+IP", orient=1, kind="duration", role="outcome",
         axis=None, panel=("time", "time_Ttrial_search")),
    dict(name="time_Ttrial_rest_mean", domain="Other", orient=1, kind="duration", role="outcome", axis=None,
         panel=("time", "time_Ttrial_rest")),
]
FEAT = {f["name"]: f for f in FEATURES}
PRETTY = {"dispersions_global_bcea_mean": "global dispersion (BCEA)", "fixation_bcea_mean": "fixation BCEA",
          "pso_bcea_mean": "PSO BCEA", "pso_duration_ms_mean": "PSO duration", "saccade_duration_ms_mean":
          "saccade duration", "fixation_duration_ms_mean": "fixation duration", "fixation_counts_per_trial_mean":
          "fixations / trial", "symbol_counts_per_trial_mean": "symbols / trial", "revisits_per_trial_mean":
          "revisits / trial", "num_of_searches_per_trial_mean": "searches / trial",
          "search_distance_per_trial_mean": "search distance / trial", "first5_last5_slope_mean":
          "first5-last5 slope", "time_Ttrial_encode_pre_mean": "encode before search",
          "time_Ttrial_encode_recheck_mean": "encode re-check", "time_Ttrial_encode_post_mean":
          "encode after search", "time_Ttrial_encode_pre_cv": "CV encode before search",
          "fixation_duration_ms_cv": "CV fixation duration", "saccade_duration_ms_cv": "CV saccade duration",
          "saccade_latency_s_mean": "saccade latency", "KD_Total": "KD total", "CCMT_Acc_Combined": "CCMT",
          "CFMT_Acc_Combined": "CFMT", "mean_typicality": "typicality", "typicality_slope_mean":
          "typicality slope", "symbols_corr_to_mean_mean": "symbol-count shape vs group",
          "time_Ttrial_search_mean": "search time", "time_Ttrial_rest_mean": "rest time"}


# ---------------------------------------------------------------- data
def load():
    """Participant table (one row per participant) and long panel table (participant,
    panel, feature, value) for every feature with panel values."""
    part = pd.read_csv(os.path.join(CSV_DIR, "participant_features.csv"))
    part = part[~part["participant"].isin(fp.EXCLUDED_PARTICIPANTS)].copy()
    part = part.rename(columns={"saccade_latency_ms_mean": "saccade_latency_s_mean"})  # values are seconds
    part[GROUP] = part[GROUP].replace({"pwMS": "MS"})
    keep = set(part["participant"])
    pf = pd.read_csv(os.path.join(CSV_DIR, "panel_features.csv"), dtype={"panel": str})
    tf = pd.read_csv(os.path.join(CSV_DIR, "trial_features.csv"), dtype={"panel": str})
    ev = pd.read_csv(os.path.join(CSV_DIR, "event_durations.csv"), dtype={"panel": str})
    tp = pd.read_csv(os.path.join(PART_DIR, "panel_time_partition.csv"), dtype={"panel": str})
    tt = pd.read_csv(os.path.join(PART_DIR, "trial_time_partition.csv"), dtype={"panel": str})

    long = []
    # panel_features columns
    for f in FEATURES:
        if f["panel"] and f["panel"][0] == "panel_features":
            d = pf[["participant", "panel", f["panel"][1]]].rename(columns={f["panel"][1]: "value"})
            long.append(d.assign(feature=f["name"]))
    # typicality panel means (trial-level feature)
    typ = tf.groupby(["participant", "panel"])["typicality"].mean().rename("value").reset_index()
    long.append(typ.assign(feature="mean_typicality"))
    # fixation / saccade durations: panel means and within-panel CV
    for et, name in [("fixation", "fixation_duration_ms"), ("saccade", "saccade_duration_ms")]:
        g = ev[ev["event_type"] == et].groupby(["participant", "panel"])["duration_ms"]
        long.append(g.mean().rename("value").reset_index().assign(feature=f"{name}_mean"))
        long.append((g.std() / g.mean()).rename("value").reset_index().assign(feature=f"{name}_cv"))
    # time budget: excluded panels blank for these features only
    tvals = tp.copy()
    tcols = [c for c in fp.TIME_BUDGET_FEATURES]
    tvals.loc[tvals["excluded_time_partition"], tcols] = np.nan
    for c in tcols:
        long.append(tvals[["participant", "panel", c]].rename(columns={c: "value"}).assign(feature=f"{c}_mean"))
    # CV of encode before search per item (merged windows hold > 1 item)
    ok = tt[tt["window_ms"].notna()].merge(tp[["participant", "panel", "excluded_time_partition"]],
                                          on=["participant", "panel"], how="left", validate="m:1")
    ok = ok[~ok["excluded_time_partition"]]
    per_item = ok["encode_pre_ms"] / ok["n_targets_in_window"]
    g = per_item.groupby([ok["participant"], ok["panel"]])
    long.append((g.std() / g.mean()).rename("value").reset_index().assign(feature="time_Ttrial_encode_pre_cv"))
    long = pd.concat(long, ignore_index=True)
    long = long[long["participant"].isin(keep)]

    # participant values for the NEW features (time budget, CVs): >= 2 panels rule
    new = [f["name"] for f in FEATURES if f["panel"] and f["panel"][0] in ("time", "cv")] + \
          ["fixation_duration_ms_cv", "saccade_duration_ms_cv"]
    for name in dict.fromkeys(new):
        d = long[long["feature"] == name]
        agg = fp.participant_from_panels(d, "value", "value_mean", n_col="n")[["participant", "value_mean"]]
        part = part.merge(agg.rename(columns={"value_mean": name}), on="participant", how="left", validate="1:1")
    part["T_item_ms"] = 90000.0 / part["score"]
    return part, long


def cached_reliability(key):
    """Existing per-event split-half (feature_pipeline / live board cache): mean raw r over
    1000 random splits of 30 events per half; Spearman-Brown corrected here."""
    d = json.load(open(os.path.join(CACHE_DIR, f"reliability_{key}.json")))["records"][0]
    r = float(np.mean(d["r"]))
    return {"r_raw": r, "r_sb": 2 * r / (1 + r), "n": len(d["participants"]), "unit": f"events ({d['l_size']}/half)"}


# ---------------------------------------------------------------- Section 1
def prepare(part, long, mode):
    """Orientation, log transform, age adjustment -> z. Returns (z table, transform log,
    age-model table, the same transform applied to the panel values)."""
    df = part.copy()
    if mode == "age_adjusted":
        df = df[df["Age_Years"].notna()].copy()
    hc = df[GROUP] == "HC"
    zcols, tlog, amod = {}, [], []
    pan = long[long["participant"].isin(df["participant"])].copy()
    pan["z"] = np.nan
    age = df.set_index("participant")["Age_Years"]
    for f in FEATURES:
        x = df[f["name"]].astype(float)
        sk0 = skew(x.dropna())
        logged = f["kind"] in ("duration", "dispersion") and abs(sk0) > SKEW_LOG and (x.dropna() > 0).all()
        xt = np.log(x) if logged else x
        xt = f["orient"] * xt
        sk1 = skew(xt.dropna() * f["orient"])
        m = pan["feature"] == f["name"]
        pv = pan.loc[m, "value"].astype(float)
        pv = f["orient"] * (np.log(pv.where(pv > 0)) if logged else pv)
        if mode == "age_adjusted":
            ok = hc & xt.notna()
            X = np.column_stack([np.ones(ok.sum()), df.loc[ok, "Age_Years"]])
            beta, *_ = np.linalg.lstsq(X, xt[ok], rcond=None)
            resid = xt[ok] - X @ beta
            sd = np.sqrt((resid ** 2).sum() / (ok.sum() - 2))
            pred = beta[0] + beta[1] * df["Age_Years"]
            z = (xt - pred) / sd
            pan.loc[m, "z"] = (pv - (beta[0] + beta[1] * pan.loc[m, "participant"].map(age))) / sd
            r_age = np.corrcoef(df.loc[ok, "Age_Years"], xt[ok])[0, 1]
            amod.append({"feature": f["name"], "n_HC": int(ok.sum()), "intercept": beta[0],
                         "slope_per_year": beta[1], "r_age_HC": r_age, "resid_sd_HC": sd})
        else:
            mu, sd = xt[hc].mean(), xt[hc].std(ddof=1)
            z = (xt - mu) / sd
            pan.loc[m, "z"] = (pv - mu) / sd
        zcols[f["name"]] = z.to_numpy()
        tlog.append({"feature": f["name"], "domain": f["domain"], "role": f["role"],
                     "sign_flipped": f["orient"] == -1, "log_transformed": logged,
                     "skew_before": sk0, "skew_after": sk1, "n_missing": int(x.isna().sum()),
                     "pct_missing": 100 * x.isna().mean()})
    z = pd.concat([df[["participant", GROUP, "Gender", "Age_Years", "score", "T_item_ms",
                       "Markov_PC1", "Markov_PC2", "Markov_PC3", "keyent_memory_pct_mean",
                       "keyent_proximity_pct_mean"]].reset_index(drop=True),
                   pd.DataFrame(zcols)], axis=1)
    return z, pd.DataFrame(tlog), pd.DataFrame(amod), pan


def outliers(z):
    rows = []
    for f in FEATURES:
        big = z[z[f["name"]].abs() > OUTLIER_Z]
        for r in big.itertuples():
            rows.append({"participant": r.participant, GROUP: getattr(r, GROUP), "feature": f["name"],
                         "z": getattr(r, f["name"])})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- Section 2: reliability
def _split_means(X, L, n_splits, rng):
    """Half means for n_splits random panel splits, the same split for every participant
    (feature_pipeline.calculate_reliability's definition). X: participants x panels."""
    k = X.shape[1]
    perms = np.array([rng.permutation(k) for _ in range(n_splits)])
    A = np.stack([X[:, p[:L]].mean(1) for p in perms])        # splits x participants
    B = np.stack([X[:, p[L:2 * L]].mean(1) for p in perms])
    return A, B


def _mean_r(A, B):
    a = A - A.mean(1, keepdims=True)
    b = B - B.mean(1, keepdims=True)
    return np.mean((a * b).sum(1) / np.sqrt((a ** 2).sum(1) * (b ** 2).sum(1)))


def sb(r):
    return 2 * r / (1 + r)


def reliability(z, pan, mode):
    rng = np.random.default_rng(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)
    rows, scat = [], {}
    grp = z.set_index("participant")[GROUP]
    for f in FEATURES:
        src = f["panel"]
        if src is None:
            continue
        if src[0] == "cache":
            c = cached_reliability(src[1])
            rows.append({"feature": f["name"], "group": "pooled", "panels_per_half": np.nan, "n": c["n"],
                         "r_raw": c["r_raw"], "r_sb": c["r_sb"], "ci_low": np.nan, "ci_high": np.nan,
                         "unit": c["unit"] + ", existing pipeline result, raw scale"})
            continue
        d = pan[pan["feature"] == f["name"]].dropna(subset=["z"])
        for L, kmin in [(2, 4), (3, 6)]:
            for g in ["pooled"] + GROUP_ORDER:
                sub = d if g == "pooled" else d[d["participant"].map(grp) == g]
                valid, X = fp.build_reliability_matrix(sub.rename(columns={"z": "zv"}), "zv", kmin)
                if valid is None or len(valid) < 10:
                    continue
                X = X.astype(float)
                r_pt, _ = fp.calculate_reliability(X, L, fp.RELIABILITY_REPETITIONS, kmin, f["name"], plot=False)
                A, B = _split_means(X, L, N_SPLITS_BOOT, rng)
                boots = []
                n = X.shape[0]
                for _ in range(N_BOOT):
                    idx = rng.integers(0, n, n)
                    boots.append(sb(_mean_r(A[:, idx], B[:, idx])))
                lo, hi = np.nanpercentile(boots, [2.5, 97.5])
                rows.append({"feature": f["name"], "group": g, "panels_per_half": L, "n": n, "r_raw": r_pt,
                             "r_sb": sb(r_pt), "ci_low": lo, "ci_high": hi,
                             "r_sb_vectorised_check": sb(_mean_r(A, B)), "unit": "panels"})
                if g == "pooled" and L == 3:
                    j = np.argsort([np.corrcoef(a, b)[0, 1] for a, b in zip(A, B)])[len(A) // 2]
                    scat[f["name"]] = (A[j], B[j], sb(r_pt), n)
    return pd.DataFrame(rows), scat


def decide(rel):
    """Primary reliability: pooled, 3 vs 3 panels; 2 vs 2 when 3 vs 3 is unavailable;
    the existing per-event value for pso_duration / saccade latency."""
    out = []
    for f in FEATURES:
        r = rel[(rel["feature"] == f["name"]) & (rel["group"] == "pooled")]
        if r.empty:
            out.append({"feature": f["name"], "reliability": np.nan, "basis": "external test (no panels)",
                        "decision": "n/a (anchor)" if f["role"] == "anchor" else "n/a"})
            continue
        r3 = r[r["panels_per_half"] == 3]
        row = r3.iloc[0] if not r3.empty else r.sort_values("panels_per_half").iloc[-1]
        val = row["r_sb"]
        basis = (f"{int(row['panels_per_half'])} vs {int(row['panels_per_half'])} panels"
                 if pd.notna(row["panels_per_half"]) else row["unit"])
        dec = "retain" if val >= REL_RETAIN else "retain (caution)" if val >= REL_CAUTION else "exclude"
        out.append({"feature": f["name"], "reliability": val, "ci_low": row["ci_low"], "ci_high": row["ci_high"],
                    "basis": basis, "decision": dec})
    return pd.DataFrame(out)


def redundancy(z, dec, roles=("pca", "cv")):
    """Clusters of retained candidates with pooled |r| > REDUNDANCY_R (connected
    components); keep the most reliable member."""
    cand = [f["name"] for f in FEATURES if f["role"] in roles and
            dec.set_index("feature").loc[f["name"], "decision"].startswith("retain")]
    R = z[cand].corr()
    adj = (R.abs() > REDUNDANCY_R) & ~np.eye(len(cand), dtype=bool)
    seen, clusters = set(), []
    for c in cand:
        if c in seen:
            continue
        stack, comp = [c], set()
        while stack:
            x = stack.pop()
            if x in comp:
                continue
            comp.add(x)
            stack += [y for y in cand if adj.loc[x, y] and y not in comp]
        seen |= comp
        if len(comp) > 1:
            clusters.append(sorted(comp))
    rel = dec.set_index("feature")["reliability"]
    rows, dropped = [], set()
    for k, cl in enumerate(clusters, 1):
        chosen = [c for c in cl if c in REDUNDANCY_KEEP]
        best = chosen[0] if chosen else max(cl, key=lambda c: rel[c])
        second = sorted(rel[cl], reverse=True)
        tie = len(second) > 1 and second[0] - second[1] < 0.02
        for c in cl:
            rows.append({"cluster": k, "feature": c, "reliability": rel[c], "kept": c == best,
                         "tie_within_.02": tie,
                         "kept_by": ("Noam 2026-11-29 (tie; interpretability)" if chosen else "highest reliability")
                         if c == best else "",
                         "max_abs_r_in_cluster": R.loc[c, [o for o in cl if o != c]].abs().max()})
            if c != best:
                dropped.add(c)
    final = [c for c in cand if c not in dropped]
    return R, pd.DataFrame(rows), final


# ---------------------------------------------------------------- figures
def _label_colors(ax, axis="y"):
    labels = ax.get_yticklabels() if axis == "y" else ax.get_xticklabels()
    inv = {v: k for k, v in PRETTY.items()}
    for t in labels:
        name = inv.get(t.get_text(), t.get_text())
        if name in FEAT:
            t.set_color(DOMAIN_COLORS[FEAT[name]["domain"]])
            t.set_fontweight("bold")


def _domain_legend(fig, domains):
    from matplotlib.patches import Patch
    fig.legend(handles=[Patch(color=DOMAIN_COLORS[d], label=d) for d in DOMAIN_COLORS if d in domains],
               loc="lower right", fontsize=8, title="domain", title_fontsize=8, frameon=False)


def fig_reliability_dots(rel, dec, z, path):
    feats = [f["name"] for f in FEATURES if f["role"] != "anchor" and f["name"] in set(rel["feature"])]
    sns.set_theme(style="whitegrid")
    fig, ax = plt.subplots(figsize=(8.5, 0.38 * len(feats) + 1.5))
    off = {"pooled": 0, "HC": -0.22, "MS": 0.22}
    mk = {"pooled": "o", "HC": "s", "MS": "^"}
    for i, name in enumerate(feats):
        for g in ["pooled"] + GROUP_ORDER:
            r = rel[(rel["feature"] == name) & (rel["group"] == g)]
            if r.empty:
                continue
            r3 = r[r["panels_per_half"] == 3]
            row = r3.iloc[0] if not r3.empty else r.iloc[-1]
            col = DOMAIN_COLORS[FEAT[name]["domain"]]
            ax.errorbar(row["r_sb"], i + off[g], xerr=[[row["r_sb"] - row["ci_low"]], [row["ci_high"] - row["r_sb"]]]
                        if pd.notna(row["ci_low"]) else None, fmt=mk[g], color=col, mec="k", mew=0.5,
                        ms=7 if g == "pooled" else 5, alpha=1 if g == "pooled" else 0.6, capsize=2, lw=1)
    ax.axvline(REL_RETAIN, color="k", ls="--", lw=0.8)
    ax.axvline(REL_CAUTION, color="k", ls=":", lw=0.8)
    ax.set_yticks(range(len(feats)), [PRETTY[f] for f in feats])
    ax.invert_yaxis()
    ax.set_xlabel("split-half reliability, Spearman-Brown corrected (95% bootstrap CI)")
    ax.set_xlim(-0.5, 1.0)  # CIs below -0.5 (small-n group splits) are clipped at the edge
    _label_colors(ax)
    from matplotlib.lines import Line2D
    ax.legend(handles=[Line2D([], [], marker=mk[g], ls="", color="grey", mec="k", label=g) for g in mk],
              loc="lower left", fontsize=8, title="o pooled, s HC, ^ MS; dashed .70, dotted .50", title_fontsize=7)
    fp.annotate_demographics(fp.demographics_text(z), on_figure=True)
    _domain_legend(fig, {FEAT[f]["domain"] for f in feats})
    fig.tight_layout(rect=(0, 0.04, 0.85, 1))
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def fig_split_scatter(scat, z, path):
    names = [f["name"] for f in FEATURES if f["name"] in scat]
    nc = 5
    nr = int(np.ceil(len(names) / nc))
    fig, axes = plt.subplots(nr, nc, figsize=(3.1 * nc, 3.0 * nr))
    for ax, name in zip(axes.flat, names):
        a, b, r, n = scat[name]
        ax.scatter(a, b, s=10, color=DOMAIN_COLORS[FEAT[name]["domain"]], edgecolor="k", lw=0.2)
        lim = [min(a.min(), b.min()), max(a.max(), b.max())]
        ax.plot(lim, lim, color="grey", lw=0.6, ls="--")
        ax.set_title(f"{PRETTY[name]}\nr_SB = {r:.2f} (n = {n})", fontsize=8)
        ax.tick_params(labelsize=6)
    for ax in list(axes.flat)[len(names):]:
        ax.axis("off")
    fig.supxlabel("half A (3 random panels), z", fontsize=9)
    fig.supylabel("half B (other 3 panels), z", fontsize=9)
    fp.annotate_demographics(fp.demographics_text(z), on_figure=True)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)


def fig_corr_heatmap(R, final, z, path):
    names = list(R.index)
    D = 1 - R.abs().to_numpy()
    np.fill_diagonal(D, 0)
    order = leaves_list(linkage(squareform(D, checks=False), "average"))
    Ro = R.iloc[order, order].rename(index=PRETTY, columns=PRETTY)
    fig, ax = plt.subplots(figsize=(0.45 * len(names) + 3, 0.45 * len(names) + 2))
    sns.heatmap(Ro, cmap="RdBu_r", vmin=-1, vmax=1, center=0, annot=True, fmt=".2f", annot_kws={"size": 6},
                square=True, cbar_kws={"shrink": 0.6, "label": "Pearson r (pooled)"}, ax=ax)
    for i, n in enumerate(np.array(names)[order]):
        for j, m in enumerate(np.array(names)[order]):
            if i != j and abs(R.loc[n, m]) > REDUNDANCY_R:
                ax.add_patch(plt.Rectangle((j, i), 1, 1, fill=False, ec="k", lw=1.5))
    _label_colors(ax, "y")
    _label_colors(ax, "x")
    ax.set_title(f"Retained candidates, clustered by |r|; black boxes = |r| > {REDUNDANCY_R}", fontsize=10)
    fp.annotate_demographics(fp.demographics_text(z), on_figure=True)
    _domain_legend(fig, {FEAT[n]["domain"] for n in names})
    fig.tight_layout(rect=(0, 0.04, 0.88, 1))
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------- main
def run_mode(part, long, mode):
    out = os.path.join(OUT_DIR, mode)
    tab, figd = os.path.join(out, "tables"), os.path.join(out, "figures")
    for d in (tab, figd):
        os.makedirs(d, exist_ok=True)
    z, tlog, amod, pan = prepare(part, long, mode)
    z.to_csv(os.path.join(tab, "participant_z_features.csv"), index=False)
    tlog.to_csv(os.path.join(tab, "s1_orientation_transform_missing.csv"), index=False)
    if not amod.empty:
        amod.to_csv(os.path.join(tab, "s1_age_models_HC.csv"), index=False)
    outl = outliers(z)
    outl.to_csv(os.path.join(tab, "s1_outliers_abs_z_gt_4.csv"), index=False)
    rel, scat = reliability(z, pan, mode)
    rel.to_csv(os.path.join(tab, "s2_split_half_reliability.csv"), index=False)
    dec = decide(rel)
    dec.to_csv(os.path.join(tab, "s2_reliability_decisions.csv"), index=False)
    R, clusters, final = redundancy(z, dec, roles=("pca",))
    Rcv, clusters_cv, final_cv = redundancy(z, dec, roles=("pca", "cv"))
    clusters.to_csv(os.path.join(tab, "s2_redundancy_clusters.csv"), index=False)
    clusters_cv.to_csv(os.path.join(tab, "s2_redundancy_clusters_with_cv.csv"), index=False)
    pd.Series(final, name="feature").to_csv(os.path.join(tab, "s2_pca_features_without_cv.csv"), index=False)
    pd.Series(final_cv, name="feature").to_csv(os.path.join(tab, "s2_pca_features_with_cv.csv"), index=False)
    fig_reliability_dots(rel, dec, z, os.path.join(figd, "s2_reliability_dotplot.png"))
    fig_split_scatter(scat, z, os.path.join(figd, "s2_split_half_scatter.png"))
    fig_corr_heatmap(Rcv, final_cv, z, os.path.join(figd, "s2_redundancy_heatmap.png"))
    return dict(z=z, tlog=tlog, amod=amod, outl=outl, rel=rel, dec=dec, clusters=clusters,
                clusters_cv=clusters_cv, final=final, final_cv=final_cv)


def main():
    part, long = load()
    res = {m: run_mode(part, long, m) for m in MODES}
    pd.set_option("display.width", 250)
    for m, r in res.items():
        print(f"\n===== {m}: N = {len(r['z'])} ({r['z'][GROUP].value_counts().to_dict()})")
        print(r["tlog"][["feature", "role", "sign_flipped", "log_transformed", "skew_before", "skew_after",
                         "pct_missing"]].round(2).to_string(index=False))
        if not r["amod"].empty:
            print(r["amod"][["feature", "n_HC", "slope_per_year", "r_age_HC"]].round(3).to_string(index=False))
        print("outliers |z|>4:", len(r["outl"]), r["outl"].round(1).to_string(index=False) if len(r["outl"]) else "")
        print(r["dec"].round(2).to_string(index=False))
        chk = r["rel"].dropna(subset=["r_sb_vectorised_check"])
        diff = (chk["r_sb"].astype(float) - chk["r_sb_vectorised_check"].astype(float)).abs().max()
        print(f"max |existing - vectorised| r_SB: {diff:.3f}")
        print("clusters:\n", r["clusters_cv"].round(2).to_string(index=False) if len(r["clusters_cv"]) else "none")
        print("PCA features (no CV):", r["final"])
        print("PCA features (with CV):", r["final_cv"])
    print("out:", OUT_DIR)


if __name__ == "__main__":
    main()
