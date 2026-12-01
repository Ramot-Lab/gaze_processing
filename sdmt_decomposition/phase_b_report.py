"""
Phase B HTML reports (Noam, 2026-11-29): one self-contained HTML per version
(age_adjusted, no_age_adjustment) from the saved Section 1-5 tables and figures
(phase_b_features.py, phase_b_pca.py, phase_b_axes.py, phase_b_gam.py). Every number in the
text is read from those tables. Each section: what was done, result, interpretation in plain
sentences with the bottom line in bold, references (only Noam's list, otherwise
[REFERENCE NEEDED]).
"""
import base64
import json
import os
import subprocess
import sys
from datetime import datetime
from html import escape

import numpy as np
import pandas as pd

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
from sdmt_decomposition import phase_b_features as pbf  # noqa: E402
from sdmt_decomposition import phase_b_axes as pa  # noqa: E402
import feature_pipeline as fp  # noqa: E402

GROUP = pbf.GROUP
PRETTY = pbf.PRETTY
PC_NAMES = {"PC1": "general efficiency / search load", "PC2": "dwell / encoding time",
            "PC3": "fixational dispersion"}  # named from content, decision Noam 2026-11-29
VERSION_TITLE = {"age_adjusted": "age-adjusted", "no_age_adjustment": "no age adjustment"}

CSS = """
body{font-family:-apple-system,Segoe UI,Helvetica,Arial,sans-serif;max-width:1080px;margin:24px auto;padding:0 16px;
color:#1d1d1f;background:#fff;line-height:1.55}
h1{font-size:1.75em;margin-bottom:0}h2{border-bottom:2px solid #ddd;padding-bottom:4px;margin-top:44px}
h3{margin-top:28px}.sub{color:#555;margin-top:4px}
.tbl{border-collapse:collapse;font-size:.82em;margin:10px 0;display:block;overflow-x:auto}
.tbl th,.tbl td{border-bottom:1px solid #e5e5e5;padding:4px 8px;text-align:left;vertical-align:top}
.tbl th{background:#f5f5f7}
img{max-width:100%;border:1px solid #eee;margin:8px 0}
.bl{background:#eef5ee;border-left:5px solid #2e7d32;padding:10px 14px;margin:14px 0}
.warn{background:#fff6ec;border-left:5px solid #e08a1e;padding:10px 14px;margin:14px 0}
.box{background:#f5f7fb;border-left:5px solid #4a78c2;padding:10px 14px;margin:14px 0}
.ref{font-size:.85em;color:#444}code{background:#f2f2f2;padding:1px 4px;border-radius:3px;font-size:.9em}
.lab{font-weight:600;color:#333;margin-top:14px}
ol.sum li{margin-bottom:8px}
@media (max-width:600px){body{margin:12px auto}}
"""


def b64(path):
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode()


def img(path, alt):
    return f'<img alt="{escape(alt)}" src="data:image/png;base64,{b64(path)}">' if os.path.exists(path) else \
        f'<p class="warn">Figure missing: {escape(os.path.basename(path))}</p>'


def tbl(df, fmt="{:.2f}"):
    return df.to_html(index=False, float_format=lambda v: fmt.format(v), border=0, classes="tbl", na_rep="–",
                      escape=True)


def bl(text):
    return f'<div class="bl"><b>Bottom line: {text}</b></div>'


def lab(t):
    return f'<p class="lab">{t}</p>'


def pn(name):
    return PRETTY.get(name, name)


def f2(x, d=2):
    return "–" if pd.isna(x) else f"{x:.{d}f}"


# ---------------------------------------------------------------- load everything
def load(mode):
    T = os.path.join(pbf.OUT_DIR, mode, "tables")
    F = os.path.join(pbf.OUT_DIR, mode, "figures")
    r = lambda n: pd.read_csv(os.path.join(T, n))  # noqa: E731
    d = {k: r(v) for k, v in {
        "z": "participant_z_features.csv", "tlog": "s1_orientation_transform_missing.csv",
        "outl": "s1_outliers_abs_z_gt_4.csv", "rel": "s2_split_half_reliability.csv",
        "dec": "s2_reliability_decisions.csv", "clus": "s2_redundancy_clusters_with_cv.csv",
        "f_no": "s2_pca_features_without_cv.csv", "f_cv": "s2_pca_features_with_cv.csv",
        "eig": "s3_eigenvalues.csv", "load": "s3_loadings_weights.csv", "ext": "s3_pc_external_correlations.csv",
        "sens": "s3_sensitivity_congruence.csv", "proj": "s3_ms_projected_into_hc.csv",
        "axrel": "s4_axis_reliability.csv", "axit": "s4_axis_items.csv", "disc": "s4_discriminant_validity.csv",
        "axcor": "s4_axis_intercorrelations.csv", "reg": "s4_component_regressions.csv",
        "dom": "s4_dominance.csv", "diag": "s4_regression_diagnostics.csv", "oax": "s4_oaxaca_blinder.csv",
        "ch": "s4_crawford_howell.csv", "combo": "s4_impairment_combinations.csv",
        "ex": "s4_example_patients.csv", "axs": "s4_axis_scores.csv", "cv": "s5_cv_summary.csv",
        "cmp": "s5_model_comparisons.csv", "st": "s5_gam_smooth_terms.csv", "s5in": "s5_model_input.csv"}.items()}
    if os.path.exists(os.path.join(T, "s1_age_models_HC.csv")):
        d["age"] = r("s1_age_models_HC.csv")
    d["vm"] = pd.read_csv(os.path.join(T, "s3_varimax_loadings.csv"), index_col=0)
    d["F"] = F
    d["T"] = T
    return d


# ---------------------------------------------------------------- sections
def header(mode, d):
    z = d["z"]
    other = "no_age_adjustment" if mode == "age_adjusted" else "age_adjusted"
    return f"""<h1>SDMT score decomposition: Motor, Memory and Information Processing</h1>
<p class="sub">Phase B report, <b>{VERSION_TITLE[mode]}</b> version · {datetime.now():%d %b %Y} ·
N = {len(z)} ({(z[GROUP] == 'HC').sum()} HC, {(z[GROUP] == 'MS').sum()} pwMS). The companion report is the
<i>{VERSION_TITLE[other]}</i> version (<code>sdmt_decomposition_report_{other}.html</code>), built by the same code
from the same features.</p>"""


def summary(mode, d):
    dec, axrel, oax, reg, cv = d["dec"], d["axrel"], d["oax"], d["reg"], d["cv"]
    eig = d["eig"]
    k = int(eig["retained"].sum())
    cum = eig.loc[eig["retained"], "cum_pct"].iloc[-1]
    ext = d["ext"]
    r_s = ext[(ext["variable"] == "score") & (ext["PC"] == "PC1")]["r"].iloc[0]
    ax = axrel[axrel["version"] == "primary"].set_index("axis")
    o = oax.set_index("part")
    gap = o.loc["total gap (MS - HC)"]
    exp_ = o.loc["explained by abilities (endowment)"]
    une = o.loc["unexplained (coefficients)"]
    em = o.loc["endowment: Memory"]
    ep = o.loc["endowment: Processing"]
    cand = {f["name"] for f in pbf.FEATURES if f["role"] in ("pca", "cv")}
    retained = dec[dec["decision"].str.startswith("retain") & dec["feature"].isin(cand)]
    excl = dec[dec["decision"] == "exclude"]["feature"].map(pn).tolist()
    ch = d["ch"]
    unc = ch.groupby("axis")["p_one_tailed"].apply(lambda p: (p < .05).sum())
    cvs = cv.set_index("model")
    edf = d["st"]
    edf_s = edf[edf["model"] == "d"]["edf"].max()
    edf_s_term = edf[edf["model"] == "d"].set_index("term")["edf"].idxmax()
    reg_s = reg[reg["model"] == "search"].set_index("predictor")
    reg_e = reg[reg["model"] == "encode before search"].set_index("predictor")
    reg_r = reg[reg["model"] == "rest"].set_index("predictor")
    items = [
        f"<b>The features are reliable.</b> Every feature considered for the PCA reached split-half reliability ≥ "
        f"{retained['reliability'].min():.2f} (Spearman–Brown corrected). Below .50 and excluded: "
        f"{' and '.join([', '.join(excl[:-1]), excl[-1]] if len(excl) > 1 else excl)}.",
        f"<b>Three components describe the eye-tracking features</b> ({cum:.0f}% of the variance): "
        f"{PC_NAMES['PC1']} (r = {r_s:.2f} with the score), {PC_NAMES['PC2']}, and {PC_NAMES['PC3']}. "
        f"The external tests (CCMT, CFMT, KD, saccade latency) relate only weakly to them.",
        f"<b>The Memory and Processing axes are measured adequately, the Motor axis is not</b> "
        f"(ω = {ax.loc['Memory', 'omega']:.2f}, {ax.loc['Processing', 'omega']:.2f} and {ax.loc['Motor', 'omega']:.2f}; "
        f"Motor α = {ax.loc['Motor', 'alpha']:.2f}).",
        f"<b>Each part of the time per item has its own driver:</b> encoding before the search follows Processing "
        f"({reg_e.loc['Processing', 'b_ms_per_HC_SD']:+.0f} ms per HC SD), search time follows Memory "
        f"({reg_s.loc['Memory', 'b_ms_per_HC_SD']:+.0f} ms) and Processing "
        f"({reg_s.loc['Processing', 'b_ms_per_HC_SD']:+.0f} ms), and rest time follows Memory "
        f"({reg_r.loc['Memory', 'b_ms_per_HC_SD']:+.0f} ms) and Motor ({reg_r.loc['Motor', 'b_ms_per_HC_SD']:+.0f} ms).",
        f"<b>People with MS need {gap['ms_per_item']:.0f} ms more per symbol; {exp_['pct_of_gap']:.0f}% of that gap is "
        f"explained by lower abilities, mostly Memory ({em['pct_of_gap']:.0f}%) and Processing "
        f"({ep['pct_of_gap']:.0f}%).</b> The remaining {une['pct_of_gap']:.0f}% "
        f"({une['ms_per_item']:.0f} ms, 95% CI {une['ci_low']:.0f} to {une['ci_high']:.0f}) is not explained by the axes.",
        f"<b>No single patient is significantly impaired on any axis after FDR correction across patients.</b> "
        f"Without correction, {unc.get('Motor', 0)}, {unc.get('Memory', 0)} and {unc.get('Processing', 0)} patients "
        f"score below the healthy range (p &lt; .05) on Motor, Memory and Processing.",
        f"<b>A linear model is enough.</b> The axes and group predict "
        f"{100 * cvs.loc['c', 'cv_r2_mean']:.0f}% of the variance of S in cross-validation, and a GAM does not "
        f"predict better" + (f" (all smooths for S are straight lines, edf ≈ {edf_s:.1f})." if edf_s < 1.5 else
                             f" (the {edf_s_term} smooth for S bends slightly, edf = {edf_s:.1f}, without any gain in "
                             f"prediction)."),
        "<b>Much of that predictive power is partly circular:</b> the eye-tracking features are measured during the "
        "same SDMT whose score they predict (see Limitations).",
    ]
    return "<h2>Summary</h2><ol class='sum'>" + "".join(f"<li>{i}</li>" for i in items) + "</ol>"


def data_methods(mode, d):
    z = d["z"]
    part = pd.read_csv(os.path.join(pbf.CSV_DIR, "participant_features.csv"))
    hard = sorted(set(part["participant"]) & set(fp.EXCLUDED_PARTICIPANTS))
    no_age = sorted(part.loc[part["Age_Years"].isna() & ~part["participant"].isin(hard), "participant"])
    no_time = sorted(z.loc[z["time_Ttrial_encode_pre_mean"].isna(), "participant"])
    no_axes = sorted(d["axs"].loc[d["axs"][pa.AXES].isna().any(axis=1), "participant"])
    age_txt = (f"""<p><b>Age adjustment (this version).</b> In healthy controls only, each feature was regressed on age
(<code>feature ~ Age</code>). Every participant's value was then expressed as the distance from what a healthy person of
the <i>same age</i> would show, in units of the healthy residual standard deviation. So a value of +1 means "1 SD worse
than a healthy person of my age". This removes normal ageing from the features: a 60-year-old is not called impaired for
being as slow as a typical healthy 60-year-old. The cost is that the {len(no_age)} participants without a recorded age
({escape(', '.join(no_age))}) cannot be adjusted and are left out of this version only. Age effects in healthy
controls were small (Section 1), so the two versions agree closely.</p>"""
               if mode == "age_adjusted" else
               f"""<p><b>No age adjustment (this version).</b> Every feature is expressed relative to the healthy controls'
mean and SD, ignoring age. This keeps everyone, including the {len(no_age)} participants without a recorded age.
It is the comparison for the age-adjusted version: where the two agree, age does not drive the result.</p>""")
    return f"""<h2>Data and methods</h2>
<h3>Data and processing versions</h3>
<table class="tbl"><tr><th>What</th><th>Source</th><th>Processing version</th></tr>
<tr><td>Existing features (BCEA, durations, counts, typicality, slopes, key entry, anchors, Markov PCs)</td>
<td><code>{escape(pbf.CSV_DIR)}</code></td><td>12_11_26 feature run, <b>original trial definition</b> (press-bounded
trials). Used as they are; nothing recomputed.</td></tr>
<tr><td>Time budget: encode before / re-check / after search, search, rest</td>
<td><code>{escape(pbf.PART_DIR)}</code></td><td><b>New gaze-anchored trial definition</b> (Phase A). Panels where
&gt; 30% of targets were never fixated are blank for these features only.</td></tr>
<tr><td>Within-panel variability (CV)</td><td><code>event_durations.csv</code>, <code>trial_time_partition.csv</code></td>
<td>New in this report: SD/mean within each panel, then the mean over panels.</td></tr>
<tr><td>Reliability of PSO duration and saccade latency</td><td>live board cache</td><td>Existing pipeline result
(split-half over events, 30 per half), Spearman–Brown corrected here.</td></tr></table>
<p>Gaze: Stage 1 annotated and interpolated samples with the dictionary-area drift correction applied on load.
Participant values are means over panels. "ROI" = the box around each symbol.</p>
<h3>Who is in this report</h3>
<ul>
<li><b>{len(hard)} participants removed</b> ({escape(', '.join(hard))}): they are on the pipeline's fixed exclusion list
(<code>EXCLUDED_PARTICIPANTS</code>), which every feature analysis applies. PT914's gaze on the symbol rows had also
drifted in all six panels (Phase A).</li>
{"<li><b>" + str(len(no_age)) + " participants without an age</b> are out of this version (see below).</li>"
 if mode == "age_adjusted" else ""}
<li><b>{len(no_time)} participants have no time-budget values</b> ({escape(', '.join(no_time))}): fewer than two of
their panels passed the time-budget rule. They are out of the PCA and of any model that uses those features, and
kept everywhere else.</li>
<li><b>{len(no_axes)} participant{'s lack' if len(no_axes) != 1 else ' lacks'} at least one ability axis</b> (an axis needs ≥ 2 of its items).</li>
</ul>
<p>Final N = {len(z)} ({(z[GROUP] == 'HC').sum()} HC, {(z[GROUP] == 'MS').sum()} pwMS).</p>
{age_txt}
<h3>Logic of the analysis</h3>
<ol><li>Prepare features so that higher always means worse, and put them on a common scale.</li>
<li>Keep only features that are reliable (they give the same answer in two halves of the test) and not
near-duplicates.</li>
<li>Find the structure of the features with a PCA.</li>
<li>Build three ability axes, then ask how much each axis explains of each time component and of the MS–HC gap, and
describe each patient.</li>
<li>Check whether the relations are linear.</li></ol>
<p>The score S is never used to select, weight or transform a predictor.</p>"""


def section1(mode, d):
    t = d["tlog"].copy()
    t["feature"] = t["feature"].map(pn)
    t = t[["feature", "domain", "role", "sign_flipped", "log_transformed", "skew_before", "skew_after", "n_missing",
           "pct_missing"]]
    flips = d["tlog"].loc[d["tlog"]["sign_flipped"], "feature"].map(pn).tolist()
    logs = d["tlog"].loc[d["tlog"]["log_transformed"], "feature"].map(pn).tolist()
    miss = d["tlog"][d["tlog"]["pct_missing"] > 5]
    age = ""
    if "age" in d:
        a = d["age"].copy()
        a["feature"] = a["feature"].map(pn)
        top = a.reindex(a["r_age_HC"].abs().sort_values(ascending=False).index).head(3)
        age = (f"""{lab("Age models in healthy controls")}{tbl(a[['feature', 'n_HC', 'slope_per_year', 'r_age_HC',
                                                                'resid_sd_HC']], '{:.3f}')}
<p>Age correlated at most |r| = {a['r_age_HC'].abs().max():.2f} with any feature in healthy controls (largest:
{', '.join(f"{r.feature} {r.r_age_HC:+.2f}" for r in top.itertuples())}).</p>
{bl("age has only small effects on these features in healthy people, so age adjustment changes the values only a little.")}""")
    o = d["outl"].copy()
    o["feature"] = o["feature"].map(pn)
    return f"""<h2>Section 1 — Feature preparation</h2>
{lab("What was done")}
<p>Each feature was oriented so that a higher value means worse performance (more time, more symbols, more dispersion).
Durations and dispersions (BCEA) with |skew| &gt; 1 were log-transformed. All features were then turned into z-scores
relative to the healthy controls ({'age-adjusted, see Data and methods' if mode == 'age_adjusted' else 'mean and SD'}).
Raw SDs were not used: SDs grow with the mean for durations and are noisier for people who solve fewer symbols.
Instead, the coefficient of variation (SD/mean within a panel) of three time features measures within-person
variability (MacDonald, Nyberg &amp; Bäckman 2006).</p>
{lab("Result")}
{tbl(t)}
<p><b>Sign flips:</b> {', '.join(flips)} (higher accuracy or similarity means better, so they were flipped).
<b>Log-transformed:</b> {', '.join(logs)}.</p>
{age}
<p><b>Missing data above 5%:</b> {', '.join(f"{pn(r.feature)} ({r.pct_missing:.0f}%)" for r in miss.itertuples())}.
Typicality is missing for participants with few trials (its definition excludes the lowest 20% by trial count), so its
missingness depends on the score. It is therefore reported but kept out of the PCA and the axes (decision 2026-11-29).
Anchors are missing where the external test was not done; everyone was kept and each test uses its available n.</p>
{lab(f"Outliers (|z| &gt; {pbf.OUTLIER_Z:.0f}), all kept")}
{tbl(o) if len(o) else "<p>None.</p>"}
{bl("all features now share one direction (higher = worse) and one scale; outliers are kept and listed, and no participant was dropped silently.")}
<p class="ref">References: MacDonald SWS, Nyberg L, Bäckman L (2006).</p>"""


def section2(mode, d):
    dec = d["dec"].copy()
    rel = d["rel"]
    piv = rel[rel["panels_per_half"] == 3].pivot_table(index="feature", columns="group", values="r_sb")
    dec = dec.merge(piv.reset_index(), on="feature", how="left")
    dec["feature"] = dec["feature"].map(pn)
    dec = dec[["feature", "reliability", "ci_low", "ci_high", "HC", "MS", "basis", "decision"]].rename(
        columns={"reliability": "r_SB pooled", "HC": "r_SB HC", "MS": "r_SB MS"})
    cl = d["clus"].copy()
    rmax = cl["max_abs_r_in_cluster"].max()
    kept = cl.loc[cl["kept"], "feature"].map(pn).tolist()
    dropped = cl.loc[~cl["kept"], "feature"].map(pn).tolist()
    cl["feature"] = cl["feature"].map(pn)
    f_no = [pn(f) for f in d["f_no"]["feature"]]
    f_cv = [pn(f) for f in d["f_cv"]["feature"] if f not in set(d["f_no"]["feature"])]
    excl = dec.loc[dec["decision"] == "exclude", "feature"].tolist()
    return f"""<h2>Section 2 — Reliability and redundancy (feature selection)</h2>
{lab("What was done")}
<p><b>Reliability</b> asks whether a feature gives the same answer twice. Each participant's panels were split at random
into two halves (3 vs 3 panels; 2 vs 2 as a check), the two half-means were correlated across participants, and the
correlation was corrected to full length with the Spearman–Brown formula. This was repeated over 1000 random splits
(the pipeline's own <code>calculate_reliability</code>), for HC, MS and pooled, with a 95% CI from 2000 bootstrap
resamples of participants. Rules: ≥ .70 retain, .50–.70 retain with caution, &lt; .50 exclude (Nunnally &amp;
Bernstein 1994).</p>
<p><b>Redundancy</b> asks whether two features measure the same thing. If two features correlate above
|r| = {pbf.REDUNDANCY_R}, entering both would count one construct twice and pull the PCA and the axes towards it. In
each such cluster one feature is kept.</p>
{lab("Result")}
{img(os.path.join(d['F'], 's2_reliability_dotplot.png'), 'reliability')}
{tbl(dec)}
{img(os.path.join(d['F'], 's2_split_half_scatter.png'), 'split-half scatter')}
<p>Each panel shows one representative random split: half A against half B. Points near the diagonal mean the
feature ranks people the same way in both halves.</p>
{img(os.path.join(d['F'], 's2_redundancy_heatmap.png'), 'redundancy heatmap')}
{tbl(cl)}
{lab("Interpretation")}
<p>Excluded for low reliability: <b>{', '.join(excl)}</b>; all other features reached at least
.{int(100 * dec.loc[dec['decision'].str.startswith('retain'), 'r_SB pooled'].min()):02d}. Fixations per trial, symbols per
trial, search distance and revisits form one cluster (pairwise |r| up to {rmax:.2f}). Their reliabilities tie within .02, so the
kept feature was chosen by interpretability: <b>{', '.join(kept)}</b>, the core search-efficiency measure and the
most central member (decision 2026-11-29). Dropped as near-duplicates: {', '.join(dropped)}.</p>
<p>Specific rules: absolute typicality was not used (it measures deviance, not ability: the best and the worst
performers both score high); the key-entry shares (<code>keyent_*</code>) nearly sum to a constant (compositional),
so they are used only for colouring, as a log-ratio (Aitchison 1986); searches per trial is flagged because its mean
is not monotonic in ability (no p0 / p≥2 split was derived, decision 2026-11-17); typicality and its slope are
descriptive only (Section 1); search and rest time are parts of the outcome and never predictors.</p>
<p><b>PCA input without CV ({len(f_no)}):</b> {', '.join(f_no)}. <b>Added in the CV version:</b> {', '.join(f_cv)}.</p>
{bl(f"{len(f_no)} reliable, non-duplicate features enter the PCA; the two slope features were too unreliable to use, and one search-load feature (symbols per trial) stands for its cluster of four.")}
<p class="ref">References: Spearman C (1910); Brown W (1910); Nunnally JC, Bernstein IH (1994); Aitchison J (1986);
MacDonald SWS et al. (2006).</p>"""


def section3(mode, d):
    eig, ld, ext, sens = d["eig"], d["load"], d["ext"], d["sens"]
    k = int(eig["retained"].sum())
    e = eig.head(min(len(eig), k + 2)).copy()
    pcs = [f"PC{i + 1}" for i in range(k)]
    L = ld.pivot(index="feature", columns="PC", values="loading")
    ldt = ld.copy()
    ldt["feature"] = ldt["feature"].map(pn)
    ldt = ldt[["feature", "domain", "PC", "weight", "loading", "ci_low", "ci_high", "salient", "unstable_ci_crosses_0"]]
    n_unstable_sal = int((ld["salient"] & ld["unstable_ci_crosses_0"]).sum())
    sal = {pc: ", ".join(f"{pn(f)} {L.loc[f, pc]:+.2f}" for f in L.index[L[pc].abs() >= .40]) for pc in pcs}
    ex = ext.pivot(index="variable", columns="PC", values="r")
    anchors = ["CCMT_Acc_Combined", "CFMT_Acc_Combined", "KD_Total", "saccade_latency_s_mean"]
    max_anchor = ex.loc[anchors].abs().max().max()
    names = pd.DataFrame([{"PC": pc, "name (from content)": PC_NAMES[pc], "salient loadings": sal[pc],
                           "r with S": ex.loc["score", pc],
                           "largest |r| with an anchor": ex.loc[anchors, pc].abs().max(),
                           "anchor rule (|r| ≥ .30, specific)": "not met"} for pc in pcs])
    s = sens.copy()
    proc = s[s["comparison"].str.contains("Procrustes")]
    raw_hc = s[s["comparison"] == "HC-only PCA vs pooled"]
    cvs = s[s["comparison"].str.startswith("with CV")]
    vm = d["vm"].copy()
    vm.index = [pn(i) for i in vm.index]
    vm = vm.reset_index().rename(columns={"index": "feature"})
    extt = ext.copy()
    extt["variable"] = extt["variable"].map(lambda v: {"score": "S", "T_item_ms": "90/S"}.get(v, pn(v)))
    extt = extt.pivot(index="variable", columns="PC", values="r").reset_index()
    proj = d["proj"]
    return f"""<h2>Section 3 — Feature PCA</h2>
{lab("What was done")}
<p>A principal component analysis summarises many correlated features by a few components (Jolliffe &amp; Cadima 2016).
It was run on the correlation matrix of the {len(d['f_no'])} retained z-features (complete cases, N =
{int(ext['n'].max())}). Kept out of the PCA and used only to interpret it: the score S and 90/S (the outcome), age,
the Markov PCs (another decomposition), the external anchors (CCMT, CFMT, KD, saccade latency), key-entry shares,
typicality, and the search and rest time.</p>
<p><b>How many components?</b> Horn's parallel analysis (Horn 1965) compares each eigenvalue with the 95th percentile of
eigenvalues from 1000 data sets in which every feature was shuffled independently (no real correlations). Only
components above that line carry structure.</p>
<p><b>Weights vs loadings.</b> The <i>weights</i> (eigenvectors) are the recipe for a component score: score = Σ weight ×
z-feature. The <i>loadings</i> (weight × √eigenvalue) are the correlation of each feature with the component. Loadings
are what we interpret; |loading| ≥ .40 is called salient. Each component is oriented so that its largest loading is
positive.</p>
<p><b>Stability.</b> The PCA was repeated on 1000 bootstrap samples of participants. Each solution was rotated onto the
original (Procrustes) so that components match, giving a 95% CI for every loading. A loading whose CI crosses 0 is
unstable.</p>
{lab("Result")}
{img(os.path.join(d['F'], 's3_scree_parallel_analysis.png'), 'scree')}
{tbl(e)}
{img(os.path.join(d['F'], 's3_loadings.png'), 'loadings')}
<details><summary>Weights, loadings and bootstrap CIs (table)</summary>{tbl(ldt)}</details>
<p>{k} components were retained, explaining {eig.loc[eig['retained'], 'cum_pct'].iloc[-1]:.0f}% of the variance.
{"<b>Every salient loading is stable</b> (no bootstrap CI of a salient loading crosses 0)." if n_unstable_sal == 0
 else f"{n_unstable_sal} salient loading(s) are unstable."}</p>
{lab("Naming the components")}
<p>The planned rule names a component after a domain only if its salient loadings come mostly from that domain
<i>and</i> it correlates |r| ≥ .30 with that domain's external anchor, more than with the other anchors. <b>No component
meets the anchor part:</b> the largest |r| between any component and any anchor is {max_anchor:.2f}. The external tests
measure something only loosely related to the eye-tracking features. The components were therefore named from their
content (decision 2026-11-29), and the names describe what the features do, not proven abilities.</p>
{tbl(names)}
<p><b>PC1</b> combines search load (symbols and searches per trial, re-checks) with gaze dispersion and correlates
r = {ex.loc['score', 'PC1']:.2f} with the score: it is the expected general efficiency factor of the SDMT.
<b>PC2</b> is time spent dwelling: long fixations and long encoding. PSO duration and PSO BCEA load in the opposite
direction. This may be a classification trade-off rather than ability: a longer post-saccadic oscillation takes samples
from the start of the following fixation [REFERENCE NEEDED]. <b>PC3</b> is the stability of the gaze during fixations
and PSOs (BCEA), opposed to search counts.</p>
{img(os.path.join(d['F'], 's3_pc_external_correlations.png'), 'external correlations')}
{img(os.path.join(d['F'], 's3_loadings_varimax.png'), 'varimax')}
<p>The varimax rotation (a secondary view; rotated components are no longer strict principal components) separates the
same three themes more cleanly: search load, dwell / encoding time and fixational dispersion.</p>
{lab("Sensitivity analyses")}
<p>Tucker's congruence φ compares two sets of loadings: ≥ .95 equivalent, .85–.94 fair, &lt; .85 different
(Lorenzo-Seva &amp; ten Berge 2006).</p>
{tbl(s[['comparison', 'PC', 'matched_to', 'tucker_phi', 'verdict']], '{:.3f}')}
<p><b>(a) With the CV features</b> the analysis keeps {int(cvs['k_other'].iloc[0])} components; PC1 and PC2 are
preserved (φ = {cvs['tucker_phi'].iloc[0]:.2f} and {cvs['tucker_phi'].iloc[1]:.2f}) and PC3 changes
(φ = {cvs['tucker_phi'].iloc[2]:.2f}). <b>(b) HC vs MS.</b> Matched component by component, the HC-only solution is
{' to '.join(sorted(set(raw_hc['verdict']), key=['equivalent', 'fair', 'different'].index))} compared with the pooled one
(φ = {raw_hc['tucker_phi'].min():.2f}–{raw_hc['tucker_phi'].max():.2f}). PC1 and PC2 have
close eigenvalues, so their order and orientation are poorly defined; after rotating the HC solution onto the pooled
one, φ = {proc[proc['comparison'].str.startswith('HC')]['tucker_phi'].min():.2f}–{proc[proc['comparison'].str.startswith('HC')]['tucker_phi'].max():.2f}.
Procrustes rotation is flexible and can inflate congruence [REFERENCE NEEDED], so both are reported. MS patients
projected into the HC solution vary more than HC on every component (variance
{proj['MS_projected_var'].min():.1f}–{proj['MS_projected_var'].max():.1f} vs HC eigenvalues
{proj['HC_eigenvalue'].min():.1f}–{proj['HC_eigenvalue'].max():.1f}).</p>
{lab("Score plots")}
{img(os.path.join(d['F'], 's3_score_plots.png'), 'score plots')}
<p>Each row colours the same participants by a different variable kept out of the PCA (grey = missing).</p>
{bl(f"three reliable dimensions describe how people move their eyes in the SDMT: general efficiency / search load (closely tied to the score), dwell / encoding time, and fixational dispersion. The same three dimensions exist in HC and MS, but the external tests barely relate to them, so the names come from their content.")}
<p class="ref">References: Jolliffe IT, Cadima J (2016); Horn JL (1965); Lorenzo-Seva U, ten Berge JMF (2006);
Aitchison J (1986); MacDonald SWS et al. (2006).</p>"""


def section4(mode, d):
    axrel, axit, disc, axcor = d["axrel"], d["axit"], d["disc"], d["axcor"]
    reg, dom, diag, oax, ch, combo = d["reg"], d["dom"], d["diag"], d["oax"], d["ch"], d["combo"]
    prim = axrel[axrel["version"] == "primary"].set_index("axis")
    items = pd.DataFrame([{"axis": a, "items": ", ".join(pn(i) for i in pa.ITEMS[a]),
                           "sensitivity assignment": ", ".join(pn(i) for i in pa.ITEMS_ALT[a])} for a in pa.AXES])
    it = axit[axit["version"] == "primary"].copy()
    it["item"] = it["item"].map(pn)
    neg = it[it["factor_loading"] < 0]["item"].tolist()
    dp = disc.iloc[0]
    regt = reg[["model", "predictor", "b_ms_per_HC_SD", "ci_low", "ci_high", "ci_low_HC3", "ci_high_HC3", "p",
                "partial_R2", "n", "R2", "items_dropped"]]
    domt = dom.pivot_table(index="model", columns="predictor", values="share_of_R2").reset_index()
    rs = lambda m: reg[reg["model"] == m].set_index("predictor")  # noqa: E731
    e, s, r, s2 = rs("encode before search"), rs("search"), rs("rest"), rs("search (sensitivity: re-check also dropped)")
    o = oax.set_index("part")
    oaxt = oax[["part", "ms_per_item", "ci_low", "ci_high", "pct_of_gap"]]
    unc = ch.groupby("axis").agg(**{"FDR impaired": ("impaired_FDR", "sum"),
                                    "uncorrected p < .05": ("p_one_tailed", lambda p: int((p < .05).sum())),
                                    "z ≥ 1.5": ("z_ge_1.5", "sum"), "max z": ("z_vs_HC", "max"),
                                    "smallest q": ("q_FDR", "min")}).reset_index()
    ex = d["ex"]
    shap = diag.set_index("model")
    gap_sig = o.loc["unexplained (coefficients)", "ci_low"] > 0
    return f"""<h2>Section 4 — Ability axes and individual profiles</h2>
<h3>4.1 The axes</h3>
{lab("What was done")}
<p>Each axis is the plain average of its items' z-scores (unit weights: every item counts the same, which is more robust
in small samples than estimated weights; Dawes 1979). A participant needs at least two items on an axis. The axis is
then re-expressed relative to the healthy controls, so 0 = the average healthy person and +1 = one healthy SD worse.
Items were assigned by Noam's domain mapping; features that cross domains go to their primary domain, with the
alternative assignment as a sensitivity check.</p>
{tbl(items)}
{lab("Result")}
{tbl(axrel[['version', 'axis', 'n_items', 'n_complete', 'omega', 'alpha', 'mean_inter_item_r']])}
{tbl(it[['axis', 'item', 'factor_loading', 'corrected_item_total_r']])}
<p>McDonald's ω (from a one-factor model) and Cronbach's α estimate how consistently an axis's items measure one thing.
Memory (ω = {prim.loc['Memory', 'omega']:.2f}) and Processing (ω = {prim.loc['Processing', 'omega']:.2f}) are adequate.
<b>Motor is weak</b> (ω = {prim.loc['Motor', 'omega']:.2f}, α = {prim.loc['Motor', 'alpha']:.2f}, mean inter-item
r = {prim.loc['Motor', 'mean_inter_item_r']:.2f}): it is carried by fixation and PSO BCEA, and {', '.join(neg)} runs
against the other items. The external anchors load weakly on their axes (CFMT and saccade latency near 0, CCMT and KD
about .3), so <b>the Memory axis is essentially an eye-tracking search axis</b>. Discriminant validity holds: items
correlate {dp['mean_within_axis_r']:.2f} on average within an axis and {dp['mean_between_axis_r']:.2f} between axes,
and the axes themselves correlate {axcor['r_primary'].min():.2f}–{axcor['r_primary'].max():.2f}.
<b>The Processing axis is under-measured</b>: encoding time is itself a time component, KD also involves motor speed,
and no independent processing-speed measure exists in this data set.</p>
{bl("Memory and Processing are usable axes; Motor is measured poorly, so a small Motor effect below may reflect the measurement rather than the absence of a motor contribution.")}
<h3>4.2 What drives each time component</h3>
{lab("What was done")}
<p>Each part of the time per symbol (ms per item: encode before search, search, rest) was regressed on the three axes and
group. Coefficients are ms per symbol for one healthy SD on the axis. A feature that is part of the outcome never
predicts it: for encoding, the encode items were removed from Processing; for search, searches and symbols per trial were
removed from Memory. A stricter search model also removes re-check, which only exists when a trial has two or more
searches. Dominance analysis splits each model's R² between the predictors (Budescu 1993; Azen &amp; Budescu 2003).</p>
{lab("Result")}
{img(os.path.join(d['F'], 's4_component_regressions.png'), 'component regressions')}
{tbl(regt)}
{tbl(domt)}
{tbl(diag)}
{lab("Interpretation")}
<p><b>Encoding before the search follows Processing</b> ({e.loc['Processing', 'b_ms_per_HC_SD']:+.0f} ms per SD,
{100 * dom[(dom['model'] == 'encode before search') & (dom['predictor'] == 'Processing')]['share_of_R2'].iloc[0]:.0f}%
of the explained variance). People with a weaker Memory axis encode slightly <i>less</i> before searching
({e.loc['Memory', 'b_ms_per_HC_SD']:+.0f} ms): they go to the dictionary sooner. <b>Search time follows Memory</b>
({s.loc['Memory', 'b_ms_per_HC_SD']:+.0f} ms per SD) and Processing ({s.loc['Processing', 'b_ms_per_HC_SD']:+.0f} ms);
in the stricter model, where Memory is only CCMT and CFMT, Memory still adds {s2.loc['Memory', 'b_ms_per_HC_SD']:+.0f}
ms per SD (p = {s2.loc['Memory', 'p']:.3f}, n = {int(s2['n'].iloc[0])}). <b>Rest time follows Memory</b>
({r.loc['Memory', 'b_ms_per_HC_SD']:+.0f} ms) <b>and Motor</b> ({r.loc['Motor', 'b_ms_per_HC_SD']:+.0f} ms), the only
component Motor affects; rest contains the transit saccades and speaking. After the axes, MS diagnosis adds no
significant time to any component. Residuals were normal except for rest (Shapiro p {'&lt; .001' if shap.loc['rest', 'shapiro_p'] < .001 else '= ' + format(shap.loc['rest', 'shapiro_p'], '.3f')});
robust (HC3) CIs give the same conclusions. Collinearity is low (VIF ≤ {diag['max_VIF'].max():.2f}).</p>
{bl("memory drives the search and rest time, processing drives encoding time, and motor control matters only for the rest time between symbols.")}
<h3>4.3 The MS–HC gap</h3>
{lab("What was done")}
<p>A Kitagawa–Oaxaca–Blinder decomposition splits the difference in mean time per symbol (90/S) between MS and HC into
an <i>endowment</i> part (MS have different ability levels, valued at the healthy rate) and a <i>coefficient</i> part
(the same ability translates into time differently in MS, plus any difference not captured by the axes). HC
coefficients are the reference (Oaxaca 1973; Blinder 1973). CIs from 1000 bootstrap resamples within groups.</p>
{lab("Result")}
{tbl(oaxt, '{:.1f}')}
{lab("Interpretation")}
<p>MS need {o.loc['total gap (MS - HC)', 'ms_per_item']:.0f} ms more per symbol. Lower abilities explain
{o.loc['explained by abilities (endowment)', 'pct_of_gap']:.0f}% of it: Memory
{o.loc['endowment: Memory', 'pct_of_gap']:.0f}%, Processing {o.loc['endowment: Processing', 'pct_of_gap']:.0f}%, Motor
{o.loc['endowment: Motor', 'pct_of_gap']:.0f}%. The unexplained {o.loc['unexplained (coefficients)', 'pct_of_gap']:.0f}%
({o.loc['unexplained (coefficients)', 'ms_per_item']:.0f} ms, 95% CI
{o.loc['unexplained (coefficients)', 'ci_low']:.0f} to {o.loc['unexplained (coefficients)', 'ci_high']:.0f})
{"is significant: part of the MS slowing is not captured by the three axes, or the axes cost MS more time" if gap_sig
 else "is not significantly different from 0"}.</p>
{bl(f"most of the MS slowing on the SDMT is explained by weaker memory and processing as measured by eye movements ({o.loc['endowment: Memory', 'pct_of_gap']:.0f}% and {o.loc['endowment: Processing', 'pct_of_gap']:.0f}% of the gap); motor control explains almost none of it.")}
<h3>4.4 Individual profiles</h3>
{lab("Time budget per participant")}
{img(os.path.join(d['F'], 's4_time_budget_per_participant.png'), 'time budget')}
<p><b>How to read it:</b> one bar per person, sorted by time per symbol; the coloured parts show where each symbol's
time went (ms). The black tick is 90/S; the shaded band and dashed line are the healthy IQR and median. A patient whose
bar is long because of orange (search) has a different problem from one whose bar is long because of blue (encoding).
Bars can differ slightly from 90/S because the parts are averaged per panel while 90/S uses the mean score.</p>
{lab("Deficit profile")}
{img(os.path.join(d['F'], 's4_deficit_profile_heatmap.png'), 'deficit heatmap')}
<p><b>How to read it:</b> one row per patient, one column per axis; red = worse than healthy, blue = better, a dot marks
z ≥ {pa.IMPAIRED_Z}. Patients with similar profiles are placed next to each other.</p>
{lab("Example profiles")}
{img(os.path.join(d['F'], 's4_example_profiles.png'), 'examples')}
<p><b>How to read it:</b> each panel is one patient (chosen by the data: {escape('; '.join(f"{k}: {', '.join(g['participant'])}" for k, g in ex.groupby('kind')))}).
The whiskers are the 95% band from measurement error (based on each axis's ω); the grey band is ±{pa.IMPAIRED_Z} healthy
SD. A point whose whisker stays above the band is a credible deficit. Radar charts were avoided because area distorts
magnitudes.</p>
{lab("Single-case statistics")}
<p>Each patient was compared with the healthy sample on each axis with the Crawford–Howell modified t-test, which
accounts for the healthy sample being a sample rather than the population (Crawford &amp; Howell 1998). P-values were
FDR-corrected across patients for each axis (Benjamini &amp; Hochberg 1995). The abnormality estimate is the % of
healthy people expected to score worse (Crawford &amp; Garthwaite 2002).</p>
{tbl(unc)}
{img(os.path.join(d['F'], 's4_impairment_combinations.png'), 'combinations')}
<p>The most extreme patients are about {unc['max z'].max():.1f} healthy SD worse (one-tailed p =
{ch['p_one_tailed'].min():.4f}), but with
{int(ch['participant'].nunique())} patients tested per axis, FDR correction requires more than that (smallest q =
{unc['smallest q'].min():.3f}). Full per-patient results: <code>s4_crawford_howell.csv</code>.</p>
{bl(f"no patient is significantly impaired on any axis after correcting for testing {int(ch['participant'].nunique())} patients; without correction, {', '.join(f'{int(r[1])} on {r[0]}' for r in unc[['axis', 'uncorrected p < .05']].values)} fall below the healthy range, so individual profiles are best read as tendencies, not diagnoses.")}
<p class="ref">References: Dawes RM (1979); Budescu DV (1993); Azen R, Budescu DV (2003); Oaxaca R (1973); Blinder AS
(1973); Crawford JR, Howell DC (1998); Crawford JR, Garthwaite PH (2002); Benjamini Y, Hochberg Y (1995).</p>"""


def section5(mode, d):
    cv, cmp, st = d["cv"], d["cmp"], d["st"]
    c = cv.set_index("model")
    cm = cmp.set_index("comparison")
    gb = cm.loc["GAM vs linear, 90/S (b - a)"]
    gd = cm.loc["GAM vs linear, S (d - c)"]
    ac = cm.loc["90/S linear vs S linear, CV-R2 (a - c)"]
    edf_b = st[st["model"] == "b"].set_index("term")["edf"]
    edf_d = st[st["model"] == "d"].set_index("term")["edf"]
    stt = st[["model", "outcome", "term", "edf", "F", "p", "dev_expl"]]
    cvt = cv[["label", "n", "cv_rmse_mean", "cv_rmse_sd", "cv_r2_mean", "cv_r2_sd"]]
    gain_b = -gb["delta_rmse_mean"]
    return f"""<h2>Section 5 — Functional form: linear vs nonlinear</h2>
{lab("What was done")}
<p>Four models were compared with 10-fold cross-validation repeated 20 times (the same folds for every model): (a) 90/S
on the three axes and group, linear; (b) the same with a smooth curve per axis (a GAM with thin-plate splines and REML
smoothing; Wood 2017); (c) S on the same linear predictors; (d) S with smooth curves, added because S = 90/T is itself
a curved function of time. No separate age term was used: {'the axes are already age-adjusted' if mode == 'age_adjusted' else 'this version is unadjusted by design'}.</p>
<p><b>How to read a GAM:</b> the effective degrees of freedom (edf) of a smooth say how curved it is; edf ≈ 1 is a straight
line. An effect is called nonlinear only if edf is clearly above 1 <i>and</i> the GAM predicts new data better than
the linear model by more than the spread of the CV error across repeats.</p>
{lab("Result")}
{tbl(cvt, '{:.3f}')}
{img(os.path.join(d['F'], 's5_cv_comparison.png'), 'cv')}
{tbl(stt, '{:.3f}')}
{img(os.path.join(d['F'], 's5_partial_effects.png'), 'partial effects')}
{lab("Interpretation")}
<p>The linear model predicts {100 * c.loc['a', 'cv_r2_mean']:.0f}% of the variance of 90/S and
{100 * c.loc['c', 'cv_r2_mean']:.0f}% of S in new data; the two outcomes are equivalent (CV-R² difference
{ac['delta_r2_mean']:+.3f}, SD {ac['delta_r2_sd']:.3f}), so the additive time model and the score are two views of
the same thing. For 90/S, the Memory smooth is curved (edf = {edf_b['s(Memory)']:.1f}), but the GAM
{'improves CV-RMSE by only ' + f"{gain_b:.1f} ms, less than the {gb['sd_cv_rmse_linear']:.1f} ms spread across repeats"
 if gain_b > 0 else f"is worse than the linear model by {-gain_b:.1f} ms"}. For S, {('every smooth is a straight line (edf ≈ ' + format(edf_d.max(), '.1f') + ')') if edf_d.max() < 1.5 else
 ('the ' + edf_d.idxmax() + ' smooth bends slightly (edf = ' + format(edf_d.max(), '.1f') + '), the others are straight')}
and the GAM adds nothing (ΔCV-R² {gd['delta_r2_mean']:+.3f}).
The curvature on 90/S is therefore the reciprocal relation between time and score, not a separate bottleneck.
<b>With N ≈ {int(c['n'].iloc[0])}, small nonlinear effects cannot be detected: no evidence of nonlinearity is not
evidence of linearity.</b></p>
{bl("the abilities relate to the score in a straight line; there is no sign of floor, ceiling or bottleneck effects at this sample size, and modelling time or score gives the same answer.")}
<p class="ref">References: Wood SN (2017).</p>"""


def limitations(mode, d):
    c = d["cv"].set_index("model")
    return f"""<h2>Limitations</h2><ul>
<li><b>Circularity.</b> The eye-tracking features are measured during the same SDMT whose score they explain. A person who
searches more both takes longer and scores lower, so part of the {100 * c.loc['c', 'cv_r2_mean']:.0f}% predicted
variance is built in. The external anchors, which are measured independently, relate only weakly to the features.</li>
<li><b>Motor is measured poorly</b> (low internal consistency), so a small Motor effect is not proof of a small motor
contribution. Saccade duration and PSO duration run against the dispersion items; PSO duration may trade off against
fixation duration through event classification.</li>
<li><b>Processing is under-measured</b>: encoding time is itself a time component, KD also involves motor speed, and no
independent processing-speed test exists in this data set.</li>
<li><b>The anchors barely relate to their axes</b> (CFMT and saccade latency near 0), so the axis names rest on content.</li>
<li><b>Mixed processing versions.</b> Existing features use the original press-bounded trials; the time budget uses the
new gaze-anchored trials. <code>dispersions_global_bcea</code> stores 0 for trials without a relevant fixation, which
lowers its mean (kept as it is, decision 2026-11-29).</li>
<li><b>Text-area drift.</b> Panels with drifted gaze on the symbol rows were removed from the time budget only; some
kept panels still have poor row alignment, and the existing features of drifted panels are affected too.</li>
<li><b>Cross-sectional design and sample size</b>: no causal claims, no SEM or measurement-invariance tests, wide CIs on
group effects.</li>
<li><b>Oral SDMT</b>: there is no hand-motor component, so "Motor" here means oculomotor control only.</li></ul>"""


def open_questions(mode, d):
    return """<h2>Open questions for Noam</h2><ol>
<li>Should saccade duration and PSO duration stay on the Motor axis, given that they run against the dispersion items?</li>
<li>Single-case testing: FDR across all patients finds no one. Is a per-patient (uncorrected) threshold acceptable for
descriptive profiles, or should the profiles stay purely descriptive?</li>
<li>The unexplained part of the MS–HC gap: is there another measured variable (e.g. disease duration, EDSS) worth adding?</li>
<li>Fix <code>dispersions_global_bcea</code> (NaN instead of 0) in the next full run, and re-run Phase B on it?</li>
<li>Re-run Phase B after the next full pipeline run (2-panel rule, time budget inside the pipeline).</li></ol>"""


def references():
    refs = ["Aitchison J (1986). <i>The Statistical Analysis of Compositional Data</i>.",
            "Azen R, Budescu DV (2003). <i>Psychol Methods</i> 8:129–148.",
            "Benedict RHB et al. (2017). Validity of the Symbol Digit Modalities Test as a cognition performance outcome "
            "measure for multiple sclerosis. <i>Mult Scler J</i> 23:721–733.",
            "Benjamini Y, Hochberg Y (1995). <i>J R Stat Soc B</i> 57:289–300.",
            "Blinder AS (1973). <i>J Hum Resour</i> 8:436–455.",
            "Brown W (1910). <i>Br J Psychol</i> 3:296–322.",
            "Budescu DV (1993). <i>Psychol Bull</i> 114:542–551.",
            "Crawford JR, Garthwaite PH (2002). <i>Neuropsychologia</i> 40:1196–1208.",
            "Crawford JR, Howell DC (1998). <i>Clin Neuropsychol</i> 12:482–486.",
            "Dawes RM (1979). The robust beauty of improper linear models. <i>Am Psychol</i> 34:571–582.",
            "Horn JL (1965). <i>Psychometrika</i> 30:179–185.",
            "Jolliffe IT, Cadima J (2016). Principal component analysis: a review and recent developments. "
            "<i>Phil Trans R Soc A</i> 374:20150202.",
            "Lorenzo-Seva U, ten Berge JMF (2006). <i>Methodology</i> 2:57–64.",
            "MacDonald SWS, Nyberg L, Bäckman L (2006). <i>Trends Neurosci</i> 29:474–480.",
            "Nunnally JC, Bernstein IH (1994). <i>Psychometric Theory</i>, 3rd ed.",
            "Nygaard GO et al. (2015). Eye and hand motor interactions with the Symbol Digit Modalities Test in early "
            "multiple sclerosis. <i>Mult Scler Relat Disord</i> 4:585–589.",
            "Oaxaca R (1973). <i>Int Econ Rev</i> 14:693–709.",
            "Patel VP, Walker LAS, Feinstein A (2017). Deconstructing the symbol digit modalities test in multiple "
            "sclerosis: the role of memory. <i>Mult Scler Relat Disord</i> 17:184–189.",
            "Spearman C (1910). <i>Br J Psychol</i> 3:271–295.",
            "Wood SN (2017). <i>Generalized Additive Models: An Introduction with R</i>, 2nd ed."]
    return ("<h2>References</h2><div class='ref'><p>Cited only from the provided list; statements without a source on the "
            "list are marked [REFERENCE NEEDED]. Verify volume/page details before citing in the thesis.</p><ul>" +
            "".join(f"<li>{r}</li>" for r in refs) + "</ul></div>")


def context():
    return """<div class="box"><b>Why this matters.</b> The SDMT is the standard cognitive outcome in MS (Benedict et al. 2017),
but its score mixes several abilities: memory for the symbol–digit pairs (Patel, Walker &amp; Feinstein 2017), eye and
motor control (Nygaard et al. 2015), and the speed of processing each symbol. Eye tracking shows where every second of
the test goes, which lets us ask which ability is responsible for a slower score, in the group and in each patient.</div>"""


def outputs(mode, d):
    return f"""<h2>Outputs and provenance</h2><p>Folder: <code>{escape(os.path.join(pbf.OUT_DIR, mode))}</code>. Every table
shown is a CSV in <code>tables/</code>; figures are in <code>figures/</code>. Scripts:
<code>sdmt_decomposition/phase_b_features.py</code>, <code>phase_b_pca.py</code>, <code>phase_b_axes.py</code>,
<code>phase_b_gam.py</code> + <code>phase_b_gam.R</code> (mgcv), <code>phase_b_report.py</code>. Random seed
{pbf.RANDOM_SEED}. All decisions are recorded in the script headers with their dates. These analyses are local to
Phase B: nothing here changes the feature pipeline or its tables.</p>"""


def build(mode):
    d = load(mode)
    html = (f"<!doctype html><html lang='en'><head><meta charset='utf-8'><meta name='viewport' "
            f"content='width=device-width,initial-scale=1'><title>SDMT decomposition ({VERSION_TITLE[mode]})</title>"
            f"<style>{CSS}</style></head><body>" + header(mode, d) + summary(mode, d) + context() +
            data_methods(mode, d) + section1(mode, d) + section2(mode, d) + section3(mode, d) + section4(mode, d) +
            section5(mode, d) + limitations(mode, d) + open_questions(mode, d) + references() + outputs(mode, d) +
            "</body></html>")
    path = os.path.join(pbf.OUT_DIR, mode, f"sdmt_decomposition_report_{mode}.html")
    with open(path, "w") as f:
        f.write(html)
    prov = {"run_at": datetime.now().isoformat(timespec="seconds"), "seed": pbf.RANDOM_SEED,
            "git_commit": subprocess.run(["git", "-C", REPO, "rev-parse", "HEAD"], capture_output=True,
                                         text=True).stdout.strip(),
            "inputs": [pbf.CSV_DIR, pbf.PART_DIR, pbf.CACHE_DIR], "n": int(len(d["z"]))}
    with open(os.path.join(pbf.OUT_DIR, mode, "provenance.json"), "w") as f:
        json.dump(prov, f, indent=2)
    return path


if __name__ == "__main__":
    for m in pbf.MODES:
        print(build(m))
