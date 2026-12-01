"""
Feature PCA (decision Noam 2026-12-01) - shared by feature_pipeline.py (saved outputs) and
live_board.py (interactive), so both show the same numbers. Replaces run_pca_pareto.

Three versions:
  gaze           the gaze features, as in Phase B (sdmt_decomposition/phase_b_*): reliable
                 (>= fp.RELIABILITY_THRESHOLD), non-redundant, with the variables in
                 OUTSIDE_REASON kept outside
  gaze_external  gaze + CCMT, CFMT, KD, saccade latency, calibration accuracy / std
  gaze_cv        gaze + the reliable CV features
Feature selection: DEFAULT_REDUNDANCY_DROP removes the redundancy cluster Phase B removed
(Noam 2026-11-29); a selection saved from the live board (selection_path, one list per
version) overrides the default - the board's dynamic redundancy tool.

Steps (never using the score to select, weight or transform anything):
  1. heatmap exclusions -> those participant x feature cells NaN (that feature only)
  2. accuracies flipped (higher = worse, like every other feature); durations /
     dispersions log-transformed when |skew| > 1 and all values > 0
  3. participants missing > MAX_MISSING_FRACTION of the features dropped from this PCA;
     z-score (pooled over the PCA sample, no age adjustment, Noam 2026-12-01); remaining
     missing cells filled with that feature's median, every filled cell recorded
  4. PCA of the correlation matrix; components retained by Horn's parallel analysis
     (95th percentile of 1000 permuted eigenvalues; Horn 1965); each PC's sign set so its
     largest-|loading| feature loads positively
  5. diagnostics per feature (which features help / harm): reliability, max |r| with
     another feature, KMO measure of sampling adequacy (Kaiser 1970; Kaiser & Rice 1974),
     communality over the retained PCs, leave-one-out Tucker congruence (Lorenzo-Seva &
     ten Berge 2006: >= .95 = equal, .85-.94 = fair similarity)
  6. PC scores x every variable kept outside: Pearson r, n, p, BH-FDR (Benjamini &
     Hochberg 1995)
"""
import json
import os

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy.stats import pearsonr, skew
from statsmodels.stats.multitest import multipletests

import feature_pipeline as fp

VERSIONS = {"gaze": "Gaze features (as Phase B)",
            "gaze_external": "Gaze + CCMT, CFMT, KD, saccade latency, calibration",
            "gaze_cv": "Gaze + CV features"}
EXTERNAL_IN = ["CCMT_Acc_Combined", "CFMT_Acc_Combined", "KD_Total", "saccade_latency_ms_mean",
               "calibration_accuracy_deg", "calibration_std"]
FLIP = {"CCMT_Acc_Combined", "CFMT_Acc_Combined"}  # accuracy: higher = better -> flipped
MAX_MISSING_FRACTION = 0.20
N_PERM = 1000
SEED = 20261201
SELECTION_FILE = "feature_pca_selection.json"
REDUNDANCY_R = 0.85  # board default for flagging a pair (Phase B redundancy threshold)

_ANCHOR = "anchor: an independent external check of what a PC means - inside, it would help build the PC it checks"
OUTSIDE_REASON = {
    "score": "outcome - predictors are never built from the score (circular)",
    "ipi_ms_mean": "inter-press interval = time per answered item, the score in time units (outcome)",
    "ipi_ms_cv": "derived from the answer presses that define the score",
    "time_Ttrial_search_mean": "outcome in Phase B (the time component the axes explain)",
    "time_Ttrial_rest_mean": "outcome in Phase B (the time component the axes explain)",
    "time_Ttrial_window_mean": "time per item = 90/S in time units (outcome)",
    "time_Ttrial_window_cv": "variability of the time per item, score-derived",
    "trial_in_search_durations_ms_mean": "older search time; search time is an outcome (time_Ttrial_search)",
    "time_in_relevant_fixations_ms_mean": "older total time on the target; split into the encode parts, "
                                          "which are inside (double counting)",
    "CCMT_Acc_Combined": _ANCHOR, "CFMT_Acc_Combined": _ANCHOR, "KD_Total": _ANCHOR,
    "saccade_latency_ms_mean": _ANCHOR + " (separate non-SDMT task)",
    "saccade_latency_ms_cv": "CV of the anchor's separate non-SDMT task; no split-half defined (no panels)",
    "calibration_accuracy_deg": "data-quality covariate, not a behaviour",
    "calibration_std": "data-quality covariate, not a behaviour",
    "Markov_PC1": "already PCs of the same gaze transitions (double counting); a second decomposition to compare",
    "Markov_PC2": "already PCs of the same gaze transitions (double counting); a second decomposition to compare",
    "Markov_PC3": "already PCs of the same gaze transitions (double counting); a second decomposition to compare",
    "mean_typicality": "descriptive only (Noam 2026-11-29)",
    "mean_typicality_abs": "descriptive only (Noam 2026-11-29)",
    "typicality_slope_mean": "descriptive only (Noam 2026-11-29)",
    "typicality_abs_slope_mean": "descriptive only (Noam 2026-11-29)",
    "symbols_corr_to_mean_mean": "descriptive only (Noam 2026-11-29)",
    "Age_Years": "covariate (shown against the PCs instead)",
    "Months_Sick": "clinical covariate",
    "group_MS": "the comparison variable",
    "Gender_F": "demographic",
}
OUTSIDE_PREFIX_REASON = {"keyent_": "percentages that sum to 100% (compositional); descriptive"}
DEFAULT_REDUNDANCY_DROP = {
    "fixation_counts_per_trial_mean": "redundant with symbols per trial (r = .96); Phase B kept symbols per trial "
                                      "(Noam 2026-11-29)",
    "revisits_per_trial_mean": "redundant with symbols per trial (r = .86); Phase B, Noam 2026-11-29",
    "search_distance_per_trial_mean": "redundant with symbols per trial (r = .93); Phase B, Noam 2026-11-29",
}


# ---------------------------------------------------------------- feature sets
def outside_reason(col):
    if col in OUTSIDE_REASON:
        return OUTSIDE_REASON[col]
    for pre, why in OUTSIDE_PREFIX_REASON.items():
        if col.startswith(pre):
            return why
    if col.endswith("_std"):
        return "SD column - variability is represented by the CV version"
    return None


def candidates(df, version, reliability):
    """Every column considered for `version`, with its status: 'candidate' (may enter),
    'outside' (kept outside - reason), 'unreliable' (reliability < threshold)."""
    unrel = fp.unreliable_features(reliability)
    rows = []
    cols = fp._select_feature_columns(df)
    reduced = set(fp._reduced_feature_columns(df, extra_exclude=fp.DOMAIN_HEATMAP_EXTRA_EXCLUDE))
    for c in cols:
        is_cv = c.endswith(fp.CV_SUFFIX)
        why = outside_reason(c)
        if version == "gaze_external" and c in EXTERNAL_IN:
            why = None
        if why is None and is_cv and version != "gaze_cv":
            why = "CV feature - in the gaze_cv version"
        if why is None and not is_cv and c not in reduced and c not in EXTERNAL_IN:
            why = "not in the reduced feature set (noise / duplicate measure)"
        if why is not None:
            rows.append({"feature": c, "status": "outside", "reason": why})
        elif c in unrel:
            rows.append({"feature": c, "status": "unreliable", "reason": f"reliability < {fp.RELIABILITY_THRESHOLD}"})
        else:
            rows.append({"feature": c, "status": "candidate", "reason": ""})
    return pd.DataFrame(rows)


def selection_path(board_root):
    return os.path.join(board_root, SELECTION_FILE)


def load_selection(path):
    if path and os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    return {}


def save_selection(path, version, features):
    sel = load_selection(path)
    sel[version] = {"features": list(features), "saved": pd.Timestamp.now().strftime("%Y-%m-%d %H:%M")}
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(sel, f, indent=1)


def default_features(df, version, reliability, sel_path=None):
    """(features, source): the saved board selection for this version when there is one
    (restricted to the current candidates), else candidates minus DEFAULT_REDUNDANCY_DROP."""
    cand = candidates(df, version, reliability)
    pool = cand.loc[cand["status"] == "candidate", "feature"].tolist()
    saved = load_selection(sel_path).get(version)
    if saved:
        feats = [f for f in saved["features"] if f in pool]
        if len(feats) >= 3:
            return feats, f"saved board selection ({saved['saved']})"
    return [f for f in pool if f not in DEFAULT_REDUNDANCY_DROP], "default (Phase B redundancy drop)"


# ---------------------------------------------------------------- core
def loggable(col):
    if col.endswith(fp.CV_SUFFIX):
        return False
    return "_ms" in col or "bcea" in col or col.startswith("time_Ttrial") or col == "KD_Total"


def prepare(df, features):
    """df: participants (exclusions already applied as NaN). Returns (Z filled, info)."""
    X = df.set_index("participant")[features].astype(float).copy()
    tlog = []
    for c in features:
        v = X[c].dropna()
        sk = float(skew(v)) if len(v) > 2 else np.nan
        flipped = c in FLIP
        if flipped:
            X[c] = -X[c]
        logged = bool(loggable(c) and len(v) and v.min() > 0 and abs(sk) > 1)
        if logged:
            X[c] = np.log(X[c])
        tlog.append({"feature": c, "flipped": flipped, "log_transformed": logged, "skew_before": sk,
                     "skew_after": float(skew(X[c].dropna())) if len(v) > 2 else np.nan, "n_missing": int(X[c].isna().sum())})
    miss = X.isna().mean(axis=1)
    dropped = miss[miss > MAX_MISSING_FRACTION].index.tolist()
    X = X.drop(index=dropped)
    Z = (X - X.mean()) / X.std(ddof=1)
    na = Z.isna()
    filled = [{"participant": Z.index[i], "feature": Z.columns[j]} for i, j in zip(*np.where(na.values))]
    Z = Z.fillna(Z.median())
    return Z, {"transforms": pd.DataFrame(tlog), "dropped": dropped, "filled": pd.DataFrame(filled,
                                                                                          columns=["participant", "feature"])}


def eig(Z):
    R = np.corrcoef(Z.values, rowvar=False)
    ev, V = np.linalg.eigh(R)
    o = np.argsort(ev)[::-1]
    ev, V = ev[o], V[:, o]
    L = V * np.sqrt(np.clip(ev, 0, None))
    s = np.sign(L[np.abs(L).argmax(0), np.arange(L.shape[1])])
    s[s == 0] = 1
    return R, ev, V * s, L * s


def parallel_analysis(Z, n_perm=N_PERM, seed=SEED):
    rng = np.random.default_rng(seed)
    X = Z.values
    perm = np.empty((n_perm, X.shape[1]))
    for i in range(n_perm):
        Xp = np.column_stack([rng.permutation(X[:, j]) for j in range(X.shape[1])])
        perm[i] = np.sort(np.linalg.eigvalsh(np.corrcoef(Xp, rowvar=False)))[::-1]
    return np.percentile(perm, 95, axis=0)


def tucker(a, b):
    return float(np.sum(a * b) / np.sqrt(np.sum(a ** 2) * np.sum(b ** 2)))


def kmo(R):
    inv = np.linalg.pinv(R)
    d = np.sqrt(np.outer(np.diag(inv), np.diag(inv)))
    P = -inv / d
    np.fill_diagonal(P, 0)
    R0 = R.copy()
    np.fill_diagonal(R0, 0)
    r2, p2 = (R0 ** 2).sum(0), (P ** 2).sum(0)
    return r2 / (r2 + p2), float(r2.sum() / (r2.sum() + p2.sum()))


def diagnostics(Z, R, L, k, reliability):
    feats = list(Z.columns)
    msa, kmo_all = kmo(R)
    rel = {} if reliability is None else reliability.set_index("feature")["reliability"].to_dict()
    R0 = pd.DataFrame(R, index=feats, columns=feats)
    rows = []
    for j, f in enumerate(feats):
        others = R0[f].drop(f).abs()
        rest = [c for c in feats if c != f]
        loo = np.nan
        if len(rest) >= 3:
            _, _, _, Lr = eig(Z[rest])
            full = np.delete(L[:, :k], j, axis=0)
            used, phis = set(), []
            for kk in range(min(k, Lr.shape[1])):
                cand = [(abs(tucker(full[:, kk], Lr[:, jj])), jj) for jj in range(min(k + 1, Lr.shape[1]))
                        if jj not in used]
                ph, jj = max(cand)
                used.add(jj)
                phis.append(ph)
            loo = min(phis)
        comm = float((L[j, :k] ** 2).sum())
        flags = []
        if rel.get(f, 1) < fp.RELIABILITY_THRESHOLD:
            flags.append("unreliable")
        if others.max() > REDUNDANCY_R:
            flags.append(f"redundant with {others.idxmax()}")
        if msa[j] < 0.5:
            flags.append("MSA < .5: shares little variance with the set")
        if comm < 0.3:
            flags.append("communality < .3: mostly its own variance")
        if loo < 0.85:
            flags.append("removing it changes the components (LOO congruence < .85)")
        rows.append({"feature": f, "domain": fp.DOMAIN_LABELS[fp.FEATURE_DOMAIN.get(fp._domain_base_name(f), "grey")],
                     "reliability": rel.get(f, np.nan), "max_abs_r": others.max(), "max_r_with": others.idxmax(),
                     "MSA": msa[j], "communality": comm, "loo_congruence_min": loo, "flags": "; ".join(flags)})
    return pd.DataFrame(rows), kmo_all


def loadings_table(L, feats, k_show):
    order = fp._order_features_by_domain(feats)
    t = pd.DataFrame(L[:, :k_show], index=feats, columns=[f"PC{i + 1}" for i in range(k_show)]).loc[order]
    dom = [fp.FEATURE_DOMAIN.get(fp._domain_base_name(f), "grey") for f in t.index]
    t.insert(0, "domain", [fp.DOMAIN_LABELS[d] for d in dom])
    t.insert(1, "domain_key", dom)
    return t.reset_index().rename(columns={"index": "feature"})


def outside_columns(df, used):
    cols = fp._select_feature_columns(df)
    return [c for c in cols if c not in used and not c.endswith("_std")]


def outside_correlations(df, scores, used, k_show):
    """df: the participant table with exclusions applied (NaN); scores: participant-indexed
    PC scores. Pearson r with pairwise deletion; BH-FDR over the whole table."""
    d = df.set_index("participant")
    d = d.assign(**{"90/S (ms per item)": 90000.0 / d["score"]}) if "score" in d.columns else d
    cols = outside_columns(df, used) + (["90/S (ms per item)"] if "score" in d.columns else [])
    rows = []
    for c in cols:
        for i in range(k_show):
            pc = f"PC{i + 1}"
            j = pd.concat([scores[pc], d[c]], axis=1, join="inner").dropna()
            if len(j) > 3 and j[c].std() > 0:
                r, p = pearsonr(j[pc], j[c])
                rows.append({"variable": c, "PC": pc, "r": r, "p": p, "n": len(j)})
    t = pd.DataFrame(rows)
    if not t.empty:
        t["p_fdr"] = multipletests(t["p"], method="fdr_bh")[1]
        t["reason_outside"] = t["variable"].map(
            lambda v: OUTSIDE_REASON["score"] if v == "90/S (ms per item)"
            else (outside_reason(v) or "not selected (redundancy / reliability / CV version)"))
    return t


def run(df_excl, features, reliability, n_perm=N_PERM):
    """df_excl: participant table, exclusions applied. Returns a result dict."""
    Z, info = prepare(df_excl, features)
    R, ev, V, L = eig(Z)
    pa = parallel_analysis(Z, n_perm=n_perm)
    k = max(1, int(np.sum(ev > pa)))
    k_show = min(max(k, 3), len(features))
    scores = pd.DataFrame(Z.values @ V[:, :k_show], index=Z.index, columns=[f"PC{i + 1}" for i in range(k_show)])
    diag, kmo_all = diagnostics(Z, R, L, k, reliability)
    p = len(features)
    var = pd.DataFrame({"PC": [f"PC{i + 1}" for i in range(p)], "eigenvalue": ev, "pct_variance": 100 * ev / p,
                        "cumulative_pct": np.cumsum(100 * ev / p), "parallel_95th": pa, "retained": ev > pa})
    sample = df_excl[df_excl["participant"].isin(Z.index)]
    return {"Z": Z, "info": info, "R": R, "ev": ev, "L": L, "k": k, "k_show": k_show, "scores": scores,
            "var": var, "diag": diag, "kmo": kmo_all, "features": features, "sample": sample,
            "loadings": loadings_table(L, features, k_show),
            "outside": outside_correlations(df_excl, scores, set(features), k_show)}


# ---------------------------------------------------------------- plotly figures (board + saved HTML)
GROUP_COLORS = {"HC": "#0072B2", "MS": "#D55E00", "pwMS": "#D55E00"}


def _demo(sample):
    return fp.demographics_text(sample).replace("\n", " | ")


def elbow_figure(res, title=""):
    v = res["var"]
    pa_pct = 100 * v["parallel_95th"] / len(v)
    fig = go.Figure()
    fig.add_bar(x=v["PC"], y=v["pct_variance"], name="variance per PC (%)", marker_color="#56B4E9",
                text=[f"{x:.1f}" for x in v["pct_variance"]], textposition="outside")
    fig.add_scatter(x=v["PC"], y=v["cumulative_pct"], mode="lines+markers", name="cumulative (%)",
                    line=dict(color="#D55E00"))
    fig.add_scatter(x=v["PC"], y=pa_pct, mode="lines", name="parallel analysis 95th pct",
                    line=dict(color="black", dash="dash"))
    fig.update_layout(template="plotly_white", height=380, yaxis=dict(range=[0, 105], title="% of variance"),
                      title=f"{title}Explained variance - {res['k']} PC(s) above parallel analysis; "
                            f"KMO = {res['kmo']:.2f}<br><sup>{_demo(res['sample'])}</sup>",
                      legend=dict(orientation="h", y=-0.2), margin=dict(t=80))
    return fig


def color_values(res, df, color_by):
    s = df.set_index("participant").reindex(res["scores"].index)
    if color_by == "group":
        return s["group"].replace({"pwMS": "MS"}), True
    return s[color_by] if color_by in s.columns else pd.Series(np.nan, index=s.index), False


def _marker(vals, discrete):
    if discrete:
        return dict(color=[GROUP_COLORS.get(g, "grey") for g in vals], size=5, line=dict(width=0.5, color="k"))
    return dict(color=vals, colorscale="Viridis", showscale=True, size=5, line=dict(width=0.5, color="k"),
                colorbar=dict(title=dict(text=vals.name if vals.name else "", side="right"), thickness=12))


def _var_label(res, i):
    return f"PC{i + 1} ({res['var']['pct_variance'].iloc[i]:.1f}%)"


def scatter3d_figure(res, df, color_by="score", names=None):
    vals, discrete = color_values(res, df, color_by)
    sc = res["scores"]
    fig = go.Figure()
    if discrete:
        for g in ["HC", "MS"]:
            m = vals == g
            fig.add_trace(go.Scatter3d(x=sc.loc[m, "PC1"], y=sc.loc[m, "PC2"], z=sc.loc[m, "PC3"], mode="markers",
                                       name=g, text=sc.index[m], hovertemplate="%{text}<extra></extra>",
                                       marker=dict(color=GROUP_COLORS[g], size=4)))
    else:
        fig.add_trace(go.Scatter3d(x=sc["PC1"], y=sc["PC2"], z=sc["PC3"], mode="markers", text=sc.index,
                                   hovertemplate="%{text}: %{marker.color:.3g}<extra></extra>",
                                   marker=dict(color=vals, colorscale="Viridis", showscale=True, size=4,
                                               colorbar=dict(title=color_by, thickness=12)), showlegend=False))
    lab = [_var_label(res, i) for i in range(3)]
    fig.update_layout(height=560, template="plotly_white", margin=dict(t=70, l=0, r=0, b=0),
                      scene=dict(xaxis_title=lab[0], yaxis_title=lab[1], zaxis_title=lab[2]),
                      title=f"PC1 x PC2 x PC3 (drag to rotate) - colour: {color_by}<br><sup>{_demo(res['sample'])}</sup>")
    return fig


def scatter2d_figure(res, df, color_by="score"):
    vals, discrete = color_values(res, df, color_by)
    sc = res["scores"]
    pairs = [(0, 1), (0, 2), (1, 2)]
    fig = make_subplots(rows=1, cols=3, subplot_titles=[f"PC{a + 1} vs PC{b + 1}" for a, b in pairs])
    for c, (a, b) in enumerate(pairs, start=1):
        if discrete:
            for g in ["HC", "MS"]:
                m = vals == g
                fig.add_trace(go.Scatter(x=sc.loc[m, f"PC{a + 1}"], y=sc.loc[m, f"PC{b + 1}"], mode="markers",
                                         name=g, legendgroup=g, showlegend=(c == 1), text=sc.index[m],
                                         hovertemplate="%{text}<extra></extra>",
                                         marker=dict(color=GROUP_COLORS[g], size=6, opacity=0.8)), row=1, col=c)
        else:
            fig.add_trace(go.Scatter(x=sc[f"PC{a + 1}"], y=sc[f"PC{b + 1}"], mode="markers", text=sc.index,
                                     showlegend=False, hovertemplate="%{text}: %{marker.color:.3g}<extra></extra>",
                                     marker=dict(color=vals, colorscale="Viridis", size=6, opacity=0.85,
                                                 showscale=(c == 3), colorbar=dict(title=color_by, thickness=12))),
                          row=1, col=c)
        fig.update_xaxes(title_text=_var_label(res, a), row=1, col=c)
        fig.update_yaxes(title_text=_var_label(res, b), row=1, col=c)
    fig.update_layout(height=400, template="plotly_white", margin=dict(t=80),
                      title=f"PC scores - colour: {color_by}<br><sup>{_demo(res['sample'])}</sup>")
    return fig


def interactive_html(res, df, out_path, color_options):
    """One HTML: the 3D plot on top, the three 2D plots below; a dropdown in each switches
    the colouring (score, group, any feature)."""
    parts = []
    for maker, is3d in ((scatter3d_figure, True), (scatter2d_figure, False)):
        figs = {c: maker(res, df, c) for c in color_options}
        n_max = max(len(f.data) for f in figs.values())
        for f in figs.values():  # same number of traces in every option (group = 2 per panel)
            while len(f.data) < n_max:
                f.add_trace(go.Scatter3d(x=[], y=[], z=[], showlegend=False) if is3d
                            else go.Scatter(x=[], y=[], showlegend=False))
        buttons = []
        for c, f in figs.items():
            upd = {"x": [list(t.x) for t in f.data], "y": [list(t.y) for t in f.data],
                   "marker": [t.marker.to_plotly_json() for t in f.data], "name": [t.name for t in f.data],
                   "text": [list(t.text) if t.text is not None else None for t in f.data],
                   "showlegend": [t.showlegend for t in f.data], "hovertemplate": [t.hovertemplate for t in f.data]}
            if is3d:
                upd["z"] = [list(t.z) for t in f.data]
            else:
                upd["xaxis"] = [t.xaxis for t in f.data]
                upd["yaxis"] = [t.yaxis for t in f.data]
            buttons.append(dict(label=c, method="update", args=[upd, {"title.text": f.layout.title.text}]))
        base = figs[color_options[0]]
        base.update_layout(updatemenus=[dict(buttons=buttons, x=1.0, y=1.18, xanchor="right", showactive=True)])
        parts.append(base.to_html(full_html=False, include_plotlyjs="cdn" if not parts else False))
    with open(out_path, "w") as f:
        f.write("<html><head><meta charset='utf-8'><title>Feature PCA</title></head><body>"
                "<p style='font-family:sans-serif;font-size:13px'>Colour: use the dropdown at the top right of "
                "each plot.</p>" + "".join(parts) + "</body></html>")


# ---------------------------------------------------------------- matplotlib (pipeline PNGs)
def _png_elbow(res, path, title):
    v = res["var"]
    fig, ax = plt.subplots(figsize=(8, 5))
    x = np.arange(1, len(v) + 1)
    ax.bar(x, v["pct_variance"], color="#56B4E9", label="variance per PC")
    ax.plot(x, v["cumulative_pct"], "o-", color="#D55E00", label="cumulative")
    ax.plot(x, 100 * v["parallel_95th"] / len(v), "k--", label="parallel analysis 95th pct")
    ax.set_xticks(x)
    ax.set_ylim(0, 105)
    ax.set_xlabel("principal component")
    ax.set_ylabel("% of variance")
    ax.set_title(f"{title}: {res['k']} PC(s) retained, KMO = {res['kmo']:.2f}", fontsize=10)
    ax.legend()
    ax.grid(alpha=0.3)
    fp.annotate_demographics(fp.demographics_text(res["sample"]), on_figure=True)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def _png_scatter(res, df, color_by, path):
    vals, discrete = color_values(res, df, color_by)
    sc = res["scores"]
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    for ax, (a, b) in zip(axes, [(0, 1), (0, 2), (1, 2)]):
        if discrete:
            for g in ["HC", "MS"]:
                m = (vals == g).values
                ax.scatter(sc.iloc[m, a], sc.iloc[m, b], color=GROUP_COLORS[g], s=25, alpha=0.8, label=g,
                           edgecolor="k", lw=0.3)
            ax.legend()
        else:
            h = ax.scatter(sc.iloc[:, a], sc.iloc[:, b], c=vals, cmap="viridis", s=25, edgecolor="k", lw=0.3)
        ax.set_xlabel(_var_label(res, a))
        ax.set_ylabel(_var_label(res, b))
        ax.grid(alpha=0.3)
    if not discrete:
        fig.colorbar(h, ax=list(axes), label=color_by, fraction=0.02)
    fig.suptitle(f"PC scores coloured by {color_by}", fontsize=11)
    fp.annotate_demographics(fp.demographics_text(res["sample"]), on_figure=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def _png_loadings(res, path, title):
    t = res["loadings"]
    pcs = [c for c in t.columns if c.startswith("PC")]
    M = t[pcs].values
    fig, ax = plt.subplots(figsize=(1.3 * len(pcs) + 4, 0.35 * len(t) + 2))
    im = ax.imshow(M, cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto")
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=8,
                    fontweight="bold" if abs(M[i, j]) >= 0.4 else "normal")
    ax.set_xticks(range(len(pcs)), [f"{p}{' *' if i < res['k'] else ''}" for i, p in enumerate(pcs)])
    ax.set_yticks(range(len(t)), t["feature"], fontsize=8)
    for lbl, d in zip(ax.get_yticklabels(), t["domain_key"]):
        lbl.set_color(fp.DOMAIN_COLORS[d])
    fig.colorbar(im, ax=ax, label="loading", fraction=0.04)
    ax.set_title(f"{title}: loadings sorted by domain (label colour = domain; * retained; bold |loading| >= .40)",
                 fontsize=9)
    fp.annotate_demographics(fp.demographics_text(res["sample"]), on_figure=True)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def _png_outside(res, path, title):
    t = res["outside"]
    if t.empty:
        return
    r = t.pivot(index="variable", columns="PC", values="r")
    q = t.pivot(index="variable", columns="PC", values="p_fdr").loc[r.index]
    fig, ax = plt.subplots(figsize=(1.3 * r.shape[1] + 5, 0.3 * len(r) + 2))
    im = ax.imshow(r.values, cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto")
    for i in range(r.shape[0]):
        for j in range(r.shape[1]):
            s = "***" if q.iloc[i, j] < .001 else "**" if q.iloc[i, j] < .01 else "*" if q.iloc[i, j] < .05 else ""
            ax.text(j, i, f"{r.iloc[i, j]:.2f}{s}", ha="center", va="center", fontsize=7)
    ax.set_xticks(range(r.shape[1]), r.columns)
    ax.set_yticks(range(len(r)), r.index, fontsize=7)
    fig.colorbar(im, ax=ax, label="Pearson r", fraction=0.04)
    ax.set_title(f"{title}: PCs x variables kept outside (stars = BH-FDR q)", fontsize=9)
    fp.annotate_demographics(fp.demographics_text(res["sample"]), on_figure=True)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def run_feature_pca(df_participants, out_dir, reliability=None, exclusions=None, sel_path=None,
                    versions=tuple(VERSIONS)):
    """Pipeline entry: every version into out_dir/<version>/ (CSVs, PNGs, interactive HTML)."""
    base = df_participants[~df_participants["participant"].isin(fp.EXCLUDED_PARTICIPANTS)].copy()
    base, applied = fp.apply_heatmap_exclusions(base, exclusions)
    os.makedirs(out_dir, exist_ok=True)
    if not applied.empty:
        applied.to_csv(os.path.join(out_dir, "applied_heatmap_exclusions.csv"), index=False)
    results = {}
    for v in versions:
        d = os.path.join(out_dir, v)
        os.makedirs(d, exist_ok=True)
        feats, source = default_features(base, v, reliability, sel_path)
        if len(feats) < 3:
            print(f"Feature PCA {v}: only {len(feats)} features - skipped.")
            continue
        res = run(base, feats, reliability)
        results[v] = res
        cand = candidates(base, v, reliability)
        cand.loc[cand["feature"].isin(feats), "status"] = "in PCA"
        cand.loc[cand["status"] == "candidate", "reason"] = cand["feature"].map(
            lambda f: DEFAULT_REDUNDANCY_DROP.get(f, "not in the saved board selection"))
        cand.loc[cand["status"] == "candidate", "status"] = "dropped (redundancy / selection)"
        cand.to_csv(os.path.join(d, "feature_status.csv"), index=False)
        with open(os.path.join(d, "selection_source.txt"), "w") as f:
            f.write(f"{source}\nselection file: {sel_path}\nexclusions: "
                    f"{exclusions.attrs.get('source') if exclusions is not None else None}\n")
        res["info"]["transforms"].to_csv(os.path.join(d, "transforms.csv"), index=False)
        res["info"]["filled"].to_csv(os.path.join(d, "median_filled_cells.csv"), index=False)
        pd.Series(res["info"]["dropped"], name="participant").to_csv(
            os.path.join(d, f"participants_dropped_over_{int(100 * MAX_MISSING_FRACTION)}pct_missing.csv"), index=False)
        res["var"].to_csv(os.path.join(d, "explained_variance.csv"), index=False)
        res["loadings"].drop(columns="domain_key").to_csv(os.path.join(d, "loadings_by_domain.csv"), index=False)
        res["scores"].to_csv(os.path.join(d, "pc_scores.csv"))
        res["diag"].to_csv(os.path.join(d, "feature_diagnostics.csv"), index=False)
        res["outside"].to_csv(os.path.join(d, "pc_correlations_with_outside_variables.csv"), index=False)
        _png_elbow(res, os.path.join(d, "elbow_explained_variance.png"), VERSIONS[v])
        _png_scatter(res, base, "score", os.path.join(d, "pc_scatter_by_score.png"))
        _png_scatter(res, base, "group", os.path.join(d, "pc_scatter_by_group.png"))
        _png_loadings(res, os.path.join(d, "loadings_by_domain.png"), VERSIONS[v])
        _png_outside(res, os.path.join(d, "pc_correlations_with_outside_variables.png"), VERSIONS[v])
        colors = ["score", "group"] + feats + [c for c in outside_columns(base, set(feats)) if c != "score"]
        interactive_html(res, base, os.path.join(d, "pca_3d_and_2d_interactive.html"), colors)
        print(f"Feature PCA {v}: {len(feats)} features, N = {len(res['scores'])}, {res['k']} PC(s) retained, "
              f"{len(res['info']['filled'])} cells median-filled ({source}) -> {d}")
    return results
