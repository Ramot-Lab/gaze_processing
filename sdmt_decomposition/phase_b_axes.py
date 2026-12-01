"""
Phase B, Section 4: ability axes, component regressions, dominance analysis, group-gap
decomposition, individual profiles and single-case statistics (Noam, 2026-11-29).
Reads the Section 1-3 outputs (phase_b_features.py, phase_b_pca.py) per report version and
writes tables/s4_* and figures/s4_*. Analysis-local: nothing here changes the feature
pipeline or its tables.

Axes (decisions Noam 2026-11-29): unit-weighted composites (Dawes 1979) = mean of the
participant's available oriented z-items (>= 2 required), then expressed relative to HC
(composite - HC mean) / HC SD, so 1 unit = 1 HC standard deviation and higher = worse.
  Motor      : global BCEA, fixation BCEA, PSO BCEA, PSO duration, saccade duration, saccade
               latency (anchor)
  Memory     : CCMT, CFMT (anchors), searches / trial, symbols / trial, encode re-check
  Processing : encode before search, encode after search, fixation duration, KD (anchor)
  Sensitivity: global BCEA -> Processing, fixation duration -> Motor.
Not in the axes: features excluded by reliability (first5_last5_slope, typicality slope)
or redundancy (fixations / trial, search distance, revisits - cluster kept symbols / trial),
descriptive-only features (typicality, symbols_corr_to_mean) and the outcome parts.

Component regressions: time_T_<part> (ms per item = panel sum / S, mean over the panels kept
by the time-budget rule, >= 2 panels) ~ Motor + Memory + Processing + GROUP, OLS, with HC3
robust CIs as a check. A feature derived from the outcome component never predicts it:
  encode before search : encode before / after search dropped from Processing
  search               : searches / trial and symbols / trial dropped from Memory
                         (counted inside the searches)
Dominance analysis: general dominance weights (Budescu 1993; Azen & Budescu 2003).
Group gap: twofold Kitagawa-Oaxaca-Blinder decomposition of mean 90/S (ms per item), HC
coefficients as reference (Oaxaca 1973; Blinder 1973); bootstrap CIs.
Single case: Crawford & Howell (1998) modified t of each patient vs the HC sample per axis,
one-tailed (worse = higher), Benjamini-Hochberg FDR across patients per axis; abnormality
= estimated % of the healthy population scoring worse (Crawford & Garthwaite 2002).
"""
import os
import sys
from itertools import combinations

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import statsmodels.api as sm
from scipy.stats import t as t_dist, shapiro
from scipy.cluster.hierarchy import linkage, leaves_list
from sklearn.decomposition import FactorAnalysis
from statsmodels.stats.multitest import multipletests
from statsmodels.stats.diagnostic import het_breuschpagan

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
from sdmt_decomposition import phase_b_features as pbf  # noqa: E402
import feature_pipeline as fp  # noqa: E402

GROUP = pbf.GROUP
SEED = pbf.RANDOM_SEED
N_BOOT = 1000
MIN_ITEMS = 2
IMPAIRED_Z = 1.5
ALPHA = 0.05
AXES = ["Motor", "Memory", "Processing"]
AXIS_COLORS = {"Motor": pbf.DOMAIN_COLORS["Motor"], "Memory": pbf.DOMAIN_COLORS["Memory"],
               "Processing": pbf.DOMAIN_COLORS["IP"]}
ITEMS = {
    "Motor": ["dispersions_global_bcea_mean", "fixation_bcea_mean", "pso_bcea_mean", "pso_duration_ms_mean",
              "saccade_duration_ms_mean", "saccade_latency_s_mean"],
    "Memory": ["CCMT_Acc_Combined", "CFMT_Acc_Combined", "num_of_searches_per_trial_mean",
               "symbol_counts_per_trial_mean", "time_Ttrial_encode_recheck_mean"],
    "Processing": ["time_Ttrial_encode_pre_mean", "time_Ttrial_encode_post_mean", "fixation_duration_ms_mean",
                   "KD_Total"],
}
ITEMS_ALT = {
    "Motor": [i for i in ITEMS["Motor"] if i != "dispersions_global_bcea_mean"] + ["fixation_duration_ms_mean"],
    "Memory": ITEMS["Memory"],
    "Processing": [i for i in ITEMS["Processing"] if i != "fixation_duration_ms_mean"] +
                  ["dispersions_global_bcea_mean"],
}
COMPONENTS = {"time_T_encode_pre": "encode before search", "time_T_search": "search", "time_T_rest": "rest"}
# (outcome column, label, items dropped per axis); the 4th model is a sensitivity check:
# encode re-check only exists in trials with >= 2 searches, so it is partly tied to search
# time - dropped as well, Memory = CCMT + CFMT only.
MODELS = [("time_T_encode_pre", "encode before search",
           {"Processing": ["time_Ttrial_encode_pre_mean", "time_Ttrial_encode_post_mean"]}),
          ("time_T_search", "search",
           {"Memory": ["num_of_searches_per_trial_mean", "symbol_counts_per_trial_mean"]}),
          ("time_T_search", "search (sensitivity: re-check also dropped)",
           {"Memory": ["num_of_searches_per_trial_mean", "symbol_counts_per_trial_mean",
                       "time_Ttrial_encode_recheck_mean"]}),
          ("time_T_rest", "rest", {})]
BUDGET_PARTS = ["encode_pre", "encode_recheck", "encode_post", "search", "rest", "edge"]
PART_COLORS = {"encode_pre": "#0072B2", "encode_recheck": "#56B4E9", "encode_post": "#CC79A7",
               "search": "#E69F00", "rest": "#999999", "edge": "#DDDDDD"}
PART_LABEL = {"encode_pre": "encode before search", "encode_recheck": "encode re-check",
              "encode_post": "encode after search", "search": "search", "rest": "rest",
              "edge": "outside analysed trials"}


# ---------------------------------------------------------------- data
def time_components():
    """Participant time_T_<part> (ms per item): panels excluded by the time-budget rule
    blank, mean of panel values over >= MIN_PANELS_PER_FEATURE panels."""
    tp = pd.read_csv(os.path.join(pbf.PART_DIR, "panel_time_partition.csv"), dtype={"panel": str})
    tp["time_T_edge"] = (tp["panel_length_ms"] - tp["window_ms"]) / tp["S_panel"]
    cols = [f"time_T_{p}" for p in BUDGET_PARTS]
    tp.loc[tp["excluded_time_partition"], cols] = np.nan
    out = tp[["participant"]].drop_duplicates()
    for c in cols:
        a = fp.participant_from_panels(tp, c, f"{c}_m", n_col="n")[["participant", f"{c}_m"]]
        out = out.merge(a.rename(columns={f"{c}_m": c}), on="participant", how="left", validate="1:1")
    return out


def composite(z, items):
    Z = z[items]
    comp = Z.mean(axis=1).where(Z.notna().sum(axis=1) >= MIN_ITEMS)
    hc = z[GROUP] == "HC"
    return (comp - comp[hc].mean()) / comp[hc].std(ddof=1)


def build_axes(z, items):
    return pd.DataFrame({a: composite(z, items[a]) for a in AXES}, index=z.index)


# ---------------------------------------------------------------- axis checks
def omega_alpha(z, items):
    X = z[items].dropna()
    Xs = (X - X.mean()) / X.std(ddof=1)
    fa = FactorAnalysis(n_components=1, random_state=0).fit(Xs.to_numpy())
    lam = fa.components_[0]
    if lam.sum() < 0:
        lam = -lam
    omega = lam.sum() ** 2 / (lam.sum() ** 2 + fa.noise_variance_.sum())
    k = len(items)
    C = Xs.corr().to_numpy()
    rbar = (C.sum() - k) / (k * (k - 1))
    alpha = k * rbar / (1 + (k - 1) * rbar)
    itc = {}
    for i in items:
        rest = Xs.drop(columns=i).mean(axis=1)
        itc[i] = np.corrcoef(Xs[i], rest)[0, 1]
    return omega, alpha, rbar, len(X), dict(zip(items, lam)), itc


def axis_checks(z, items, label):
    rows, irows = [], []
    for a in AXES:
        om, al, rbar, n, lam, itc = omega_alpha(z, items[a])
        rows.append({"version": label, "axis": a, "n_items": len(items[a]), "n_complete": n, "omega": om,
                     "alpha": al, "mean_inter_item_r": rbar})
        for i in items[a]:
            irows.append({"version": label, "axis": a, "item": i, "factor_loading": lam[i],
                          "corrected_item_total_r": itc[i]})
    # discriminant validity: mean within-axis inter-item r vs mean between-axis item r
    allit = [i for a in AXES for i in items[a]]
    R = z[allit].corr()
    within, between = [], []
    for a in AXES:
        for b in AXES:
            v = R.loc[items[a], items[b]].to_numpy()
            if a == b:
                within += list(v[~np.eye(len(v), dtype=bool)])
            elif a < b:
                between += list(v.ravel())
    disc = {"version": label, "mean_within_axis_r": np.nanmean(within), "mean_between_axis_r": np.nanmean(between)}
    return pd.DataFrame(rows), pd.DataFrame(irows), disc


# ---------------------------------------------------------------- regressions
def fit_ols(y, X):
    Xc = sm.add_constant(X)
    m = sm.OLS(y, Xc).fit()
    return m, m.get_robustcov_results("HC3")


def partial_r2(m):
    t = m.tvalues.drop("const")
    return t ** 2 / (t ** 2 + m.df_resid)


def dominance(y, X):
    preds = list(X.columns)
    r2 = {(): 0.0}
    for k in range(1, len(preds) + 1):
        for s in combinations(preds, k):
            r2[s] = sm.OLS(y, sm.add_constant(X[list(s)])).fit().rsquared
    gen = {}
    for p in preds:
        others = [q for q in preds if q != p]
        lvl = []
        for k in range(len(others) + 1):
            inc = [r2[tuple(sorted(s + (p,), key=preds.index))] - r2[tuple(sorted(s, key=preds.index))]
                   for s in combinations(others, k)]
            lvl.append(np.mean(inc))
        gen[p] = np.mean(lvl)
    full = r2[tuple(preds)]
    return {p: (v, v / full) for p, v in gen.items()}, full


def component_regressions(z, ax_items, comps):
    rows, drows, diag = [], [], []
    for c, lab, drop in MODELS:
        items = {a: [i for i in ax_items[a] if i not in drop.get(a, [])] for a in AXES}
        ax = build_axes(z, items)
        d = pd.concat([z[["participant", GROUP]], ax], axis=1).merge(comps[["participant", c]], on="participant")
        d["MS"] = (d[GROUP] == "MS").astype(float)
        d = d.dropna(subset=AXES + ["MS", c])
        y = d[c]
        m, mr = fit_ols(y, d[AXES + ["MS"]])
        pr2 = partial_r2(m)
        ci, cir = m.conf_int(), pd.DataFrame(mr.conf_int(), index=m.params.index)
        for p in AXES + ["MS"]:
            rows.append({"component": c, "model": lab, "label": lab, "predictor": p if p != "MS" else "GROUP (MS vs HC)",
                         "b_ms_per_HC_SD": m.params[p], "ci_low": ci.loc[p, 0], "ci_high": ci.loc[p, 1],
                         "ci_low_HC3": cir.loc[p, 0], "ci_high_HC3": cir.loc[p, 1], "p": m.pvalues[p],
                         "partial_R2": pr2[p], "n": int(m.nobs), "R2": m.rsquared, "R2_adj": m.rsquared_adj,
                         "items_dropped": "; ".join(f"{a}: {', '.join(pbf.PRETTY[i] for i in v)}"
                                                    for a, v in drop.items()) or "none"})
        dom, full = dominance(y, d[AXES + ["MS"]])
        for p, (v, share) in dom.items():
            drows.append({"component": c, "model": lab, "predictor": p if p != "MS" else "GROUP", "general_dominance_R2": v,
                          "share_of_R2": share, "R2": full})
        bp = het_breuschpagan(m.resid, m.model.exog)
        diag.append({"component": c, "model": lab, "n": int(m.nobs), "shapiro_W_resid": shapiro(m.resid)[0],
                     "shapiro_p": shapiro(m.resid)[1], "breusch_pagan_p": bp[1],
                     "max_VIF": max(1 / (1 - sm.OLS(d[p], sm.add_constant(d[[q for q in AXES + ['MS'] if q != p]]))
                                         .fit().rsquared) for p in AXES + ["MS"])})
    return pd.DataFrame(rows), pd.DataFrame(drows), pd.DataFrame(diag)


def oaxaca(d, y_col, preds, rng):
    def once(dd):
        hc, ms = dd[dd[GROUP] == "HC"], dd[dd[GROUP] == "MS"]
        bh = sm.OLS(hc[y_col], sm.add_constant(hc[preds])).fit().params
        bm = sm.OLS(ms[y_col], sm.add_constant(ms[preds])).fit().params
        xh = np.r_[1, hc[preds].mean().to_numpy()]
        xm = np.r_[1, ms[preds].mean().to_numpy()]
        gap = ms[y_col].mean() - hc[y_col].mean()
        endow = (xm - xh) * bh.to_numpy()
        coef = xm * (bm.to_numpy() - bh.to_numpy())
        return np.r_[gap, endow[1:].sum(), coef.sum(), endow[1:], coef[1:], coef[0]]
    est = once(d)
    boots = []
    for _ in range(N_BOOT):
        dd = pd.concat([g.sample(len(g), replace=True, random_state=int(rng.integers(1e9)))
                        for _, g in d.groupby(GROUP)])
        boots.append(once(dd))
    lo, hi = np.percentile(np.array(boots), [2.5, 97.5], axis=0)
    names = (["total gap (MS - HC)", "explained by abilities (endowment)", "unexplained (coefficients)"] +
             [f"endowment: {p}" for p in preds] + [f"coefficient: {p}" for p in preds] + ["coefficient: intercept"])
    return pd.DataFrame({"part": names, "ms_per_item": est, "ci_low": lo, "ci_high": hi,
                         "pct_of_gap": 100 * est / est[0]})


# ---------------------------------------------------------------- single case
def crawford_howell(ax):
    hc = ax[ax[GROUP] == "HC"]
    rows = []
    for a in AXES:
        h = hc[a].dropna()
        n, mu, sd = len(h), h.mean(), h.std(ddof=1)
        ms = ax[(ax[GROUP] == "MS") & ax[a].notna()]
        t = (ms[a] - mu) / (sd * np.sqrt((n + 1) / n))
        p = t_dist.sf(t, n - 1)
        rej, q, _, _ = multipletests(p, alpha=ALPHA, method="fdr_bh")
        for pid, tv, pv, qv, rj, zv in zip(ms["participant"], t, p, q, rej, ms[a]):
            rows.append({"participant": pid, "axis": a, "z_vs_HC": zv, "t_CH": tv, "df": n - 1, "p_one_tailed": pv,
                         "q_FDR": qv, "impaired_FDR": rj, "abnormality_pct_healthy_worse": 100 * pv,
                         "z_ge_1.5": zv >= IMPAIRED_Z})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- figures
def _demo(df, fig):
    fp.annotate_demographics(fp.demographics_text(df), on_figure=True)


def fig_time_budget(df, path):
    parts = [f"time_T_{p}" for p in BUDGET_PARTS]
    d = df.dropna(subset=parts).copy()
    d["total"] = d[parts].sum(axis=1)
    hc_t = d.loc[d[GROUP] == "HC", "T_item_ms"]
    q1, med, q3 = hc_t.quantile([.25, .5, .75])
    fig, axes = plt.subplots(1, 2, figsize=(13, 0.085 * d[GROUP].value_counts().max() * 2 + 2), sharex=True)
    for ax, g in zip(axes, pbf.GROUP_ORDER):
        s = d[d[GROUP] == g].sort_values("T_item_ms").reset_index(drop=True)
        left = np.zeros(len(s))
        for p in BUDGET_PARTS:
            v = s[f"time_T_{p}"].to_numpy()
            ax.barh(np.arange(len(s)), v, left=left, color=PART_COLORS[p], height=0.85, label=PART_LABEL[p], lw=0)
            left += v
        ax.scatter(s["T_item_ms"], np.arange(len(s)), marker="|", color="k", s=25, label="90/S", zorder=3)
        ax.axvspan(q1, q3, color="k", alpha=0.07, label="HC IQR of 90/S")
        ax.axvline(med, color="k", lw=0.8, ls="--", label="HC median of 90/S")
        ax.set_yticks([])
        ax.set_title(f"{g} (n = {len(s)}), sorted by 90/S", fontsize=10)
        ax.set_xlabel("ms per item")
    axes[0].legend(fontsize=7, loc="lower right")
    _demo(d, fig)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(path, dpi=140, bbox_inches="tight")
    plt.close(fig)


def fig_deficit_heatmap(ax_df, path):
    ms = ax_df[ax_df[GROUP] == "MS"].dropna(subset=AXES).set_index("participant")
    order = leaves_list(linkage(ms[AXES].to_numpy(), "ward"))
    m = ms.iloc[order][AXES]
    fig, ax = plt.subplots(figsize=(4.8, 0.17 * len(m) + 2))
    lim = max(3, np.nanmax(np.abs(m.to_numpy())))
    sns.heatmap(m, cmap="RdBu_r", center=0, vmin=-lim, vmax=lim, cbar_kws={"label": "z vs HC (higher = worse)"},
                ax=ax, yticklabels=True)
    for i in range(len(m)):
        for j in range(3):
            if m.iloc[i, j] >= IMPAIRED_Z:
                ax.text(j + 0.5, i + 0.5, "•", ha="center", va="center", fontsize=9, color="k")
    ax.tick_params(axis="y", labelsize=5)
    ax.set_title(f"MS deficit profile (• = z >= {IMPAIRED_Z}); rows clustered", fontsize=9)
    ax.set_ylabel("")
    _demo(ms.reset_index(), fig)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def pick_examples(ax_df):
    ms = ax_df[ax_df[GROUP] == "MS"].dropna(subset=AXES).copy()
    pick = {}
    for a in ["Motor", "Memory"]:
        others = [b for b in AXES if b != a]
        ms[f"dom_{a}"] = ms[a] - ms[others].max(axis=1)
        cand = ms[(ms[a] >= IMPAIRED_Z)].sort_values(f"dom_{a}", ascending=False)
        if len(cand) < 2:
            cand = ms.sort_values(f"dom_{a}", ascending=False)
        pick[f"mainly {a.lower()}"] = cand["participant"].head(2).tolist()
    used = sum(pick.values(), [])
    ms["second_highest"] = ms[AXES].apply(lambda r: np.sort(r.to_numpy())[-2], axis=1)
    pick["mixed"] = ms[~ms["participant"].isin(used)].sort_values("second_highest", ascending=False)[
        "participant"].head(2).tolist()
    return pick


def fig_examples(ax_df, pick, omegas, path):
    sem = {a: np.sqrt(max(1 - omegas[a], 0)) for a in AXES}  # SEM in z units (unit-variance axis)
    fig, axes = plt.subplots(1, 6, figsize=(15, 3.6), sharey=True)
    i = 0
    for kind, pids in pick.items():
        for pid in pids:
            ax = axes[i]
            r = ax_df[ax_df["participant"] == pid].iloc[0]
            for j, a in enumerate(AXES):
                ax.errorbar(j, r[a], yerr=1.96 * sem[a], fmt="o", color=AXIS_COLORS[a], mec="k", ms=8, capsize=4)
            ax.axhspan(-IMPAIRED_Z, IMPAIRED_Z, color="grey", alpha=0.12)
            ax.axhline(0, color="k", lw=0.6)
            ax.set_xticks(range(3), AXES, rotation=30, fontsize=8)
            ax.set_title(f"{pid}\n({kind})", fontsize=9)
            i += 1
    axes[0].set_ylabel("axis z vs HC (higher = worse)")
    _demo(ax_df[ax_df["participant"].isin(sum(pick.values(), []))], fig)
    fig.suptitle(f"Example profiles; whiskers = 95% band from measurement error (SEM = sqrt(1 - omega)); "
                 f"grey band = +-{IMPAIRED_Z}", fontsize=9)
    fig.tight_layout(rect=(0, 0.06, 1, 0.93))
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def fig_combinations(ch, ax_df, path):
    imp = ch.pivot(index="participant", columns="axis", values="impaired_FDR").reindex(columns=AXES).fillna(False)
    combo = imp.apply(lambda r: " + ".join(a for a in AXES if r[a]) or "none", axis=1)
    counts = combo.value_counts()
    fig, ax = plt.subplots(figsize=(7, 3.5))
    ax.barh(counts.index[::-1], counts.values[::-1], color="#0072B2")
    for y, v in enumerate(counts.values[::-1]):
        ax.text(v + 0.3, y, str(v), va="center", fontsize=8)
    ax.set_xlabel("MS patients")
    ax.set_title("Impaired axes per patient (Crawford-Howell, FDR q < .05)", fontsize=9)
    _demo(ax_df[ax_df[GROUP] == "MS"], fig)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return counts.rename_axis("impaired_axes").reset_index(name="n_patients")


def fig_regressions(reg, path, demo_df):
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6), sharey=True)
    for ax, (c, lab) in zip(axes, COMPONENTS.items()):
        r = reg[reg["model"] == lab].reset_index(drop=True)
        for i, row in r.iterrows():
            col = AXIS_COLORS.get(row["predictor"], "#444444")
            ax.errorbar(row["b_ms_per_HC_SD"], i, xerr=[[row["b_ms_per_HC_SD"] - row["ci_low"]],
                                                         [row["ci_high"] - row["b_ms_per_HC_SD"]]],
                        fmt="o", color=col, mec="k", capsize=3)
        ax.axvline(0, color="k", lw=0.6)
        ax.set_yticks(range(len(r)), r["predictor"])
        ax.invert_yaxis()
        ax.set_title(f"{lab} (R² = {r['R2'].iloc[0]:.2f}, n = {r['n'].iloc[0]})", fontsize=9)
        ax.set_xlabel("ms per item per 1 HC SD (95% CI)")
    _demo(demo_df, fig)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------- per version
def run_mode(mode):
    rng = np.random.default_rng(SEED)
    base = os.path.join(pbf.OUT_DIR, mode)
    tab, figd = os.path.join(base, "tables"), os.path.join(base, "figures")
    z = pd.read_csv(os.path.join(tab, "participant_z_features.csv"))
    comps = time_components()
    ax = build_axes(z, ITEMS)
    ax_df = pd.concat([z[["participant", GROUP, "Gender", "Age_Years", "score", "T_item_ms"]], ax], axis=1)
    ax_df = ax_df.merge(comps, on="participant", how="left", validate="1:1")
    ax_df.to_csv(os.path.join(tab, "s4_axis_scores.csv"), index=False)

    checks, items_tab, disc = axis_checks(z, ITEMS, "primary")
    checks_alt, items_alt, disc_alt = axis_checks(z, ITEMS_ALT, "sensitivity (global BCEA -> Processing, "
                                                               "fixation duration -> Motor)")
    pd.concat([checks, checks_alt]).to_csv(os.path.join(tab, "s4_axis_reliability.csv"), index=False)
    pd.concat([items_tab, items_alt]).to_csv(os.path.join(tab, "s4_axis_items.csv"), index=False)
    pd.DataFrame([disc, disc_alt]).to_csv(os.path.join(tab, "s4_discriminant_validity.csv"), index=False)
    ax_alt = build_axes(z, ITEMS_ALT)
    axcorr = pd.concat([ax.corr().stack().rename("r_primary"), ax_alt.corr().stack().rename("r_sensitivity")],
                       axis=1).reset_index().rename(columns={"level_0": "axis_a", "level_1": "axis_b"})
    axcorr = axcorr[axcorr["axis_a"] < axcorr["axis_b"]]
    axcorr.to_csv(os.path.join(tab, "s4_axis_intercorrelations.csv"), index=False)

    reg, dom, diag = component_regressions(z, ITEMS, comps)
    reg_alt, dom_alt, _ = component_regressions(z, ITEMS_ALT, comps)
    reg.to_csv(os.path.join(tab, "s4_component_regressions.csv"), index=False)
    reg_alt.to_csv(os.path.join(tab, "s4_component_regressions_sensitivity.csv"), index=False)
    dom.to_csv(os.path.join(tab, "s4_dominance.csv"), index=False)
    diag.to_csv(os.path.join(tab, "s4_regression_diagnostics.csv"), index=False)

    d = ax_df.dropna(subset=AXES + ["T_item_ms"])
    oax = oaxaca(d, "T_item_ms", AXES, rng)
    oax["n_HC"], oax["n_MS"] = (d[GROUP] == "HC").sum(), (d[GROUP] == "MS").sum()
    oax.to_csv(os.path.join(tab, "s4_oaxaca_blinder.csv"), index=False)

    ch = crawford_howell(ax_df)
    ch.to_csv(os.path.join(tab, "s4_crawford_howell.csv"), index=False)
    omegas = checks.set_index("axis")["omega"].to_dict()
    pick = pick_examples(ax_df)
    combos = fig_combinations(ch, ax_df, os.path.join(figd, "s4_impairment_combinations.png"))
    combos.to_csv(os.path.join(tab, "s4_impairment_combinations.csv"), index=False)
    fig_time_budget(ax_df, os.path.join(figd, "s4_time_budget_per_participant.png"))
    fig_deficit_heatmap(ax_df, os.path.join(figd, "s4_deficit_profile_heatmap.png"))
    fig_examples(ax_df, pick, omegas, os.path.join(figd, "s4_example_profiles.png"))
    fig_regressions(reg, os.path.join(figd, "s4_component_regressions.png"), ax_df.dropna(subset=AXES))
    pd.DataFrame([(k, p) for k, v in pick.items() for p in v], columns=["kind", "participant"]).to_csv(
        os.path.join(tab, "s4_example_patients.csv"), index=False)
    return dict(checks=pd.concat([checks, checks_alt]), items=pd.concat([items_tab, items_alt]),
                disc=pd.DataFrame([disc, disc_alt]), axcorr=axcorr, reg=reg, reg_alt=reg_alt, dom=dom, diag=diag,
                oax=oax, ch=ch, combos=combos, pick=pick, n=ax_df[AXES].notna().all(axis=1).sum())


def main():
    pd.set_option("display.width", 250)
    pd.set_option("display.max_colwidth", 60)
    for mode in pbf.MODES:
        r = run_mode(mode)
        print(f"\n===== {mode}: participants with all three axes = {r['n']}")
        print(r["checks"].round(2).to_string(index=False))
        print(r["items"][r["items"]["version"] == "primary"].round(2).to_string(index=False))
        print(r["disc"].round(2).to_string(index=False))
        print(r["axcorr"].round(2).to_string(index=False))
        print(r["reg"][["label", "predictor", "b_ms_per_HC_SD", "ci_low", "ci_high", "p", "partial_R2", "n", "R2"]]
              .round(3).to_string(index=False))
        print(r["dom"].round(3).to_string(index=False))
        print(r["diag"].round(3).to_string(index=False))
        print(r["oax"].round(1).to_string(index=False))
        ch = r["ch"]
        print(ch.groupby("axis")[["impaired_FDR", "z_ge_1.5"]].sum())
        print(r["combos"].to_string(index=False))
        print("examples:", r["pick"])


if __name__ == "__main__":
    main()
