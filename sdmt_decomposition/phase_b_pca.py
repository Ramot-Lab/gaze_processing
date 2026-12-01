"""
Phase B, Section 3: feature PCA (Noam, 2026-11-29). Reads the Section 1-2 outputs of
phase_b_features.py (participant_z_features.csv, s2_pca_features_{without,with}_cv.csv,
s2_reliability_decisions.csv) for each report version and writes tables/s3_* and
figures/s3_* next to them.

Method (Jolliffe & Cadima 2016):
  - PCA of the correlation matrix of the oriented (higher = worse), age-adjusted or
    HC-referenced z-features retained by reliability and redundancy; complete cases.
  - Retention: Horn's (1965) parallel analysis, 1000 column-wise permutations, 95th
    percentile of the permuted eigenvalues.
  - Weights = eigenvectors (how a score is computed); loadings = eigenvector x sqrt(eigen-
    value) = correlation of the feature with the component (what is interpreted).
    |loading| >= .40 salient. Sign: the largest-|loading| feature of each PC is positive.
  - Stability: 1000 participant bootstraps, each solution aligned to the original by
    orthogonal Procrustes rotation; 95 % percentile CI per loading; unstable = CI crosses 0.
  - Sensitivity: (a) with vs without the CV features (MacDonald et al. 2006);
    (b) PCA fitted on HC only, MS projected into it; HC-only and MS-only solutions vs the
    pooled one with Tucker's congruence (Lorenzo-Seva & ten Berge 2006: >= .95 equivalent,
    .85-.94 fair, < .85 different).
  - Unrotated first; varimax as a secondary view (no longer strict PCs after rotation).
  - Naming: a PC is named after a domain only if most of its salient loadings come from
    that domain AND it correlates |r| >= .30 with that domain's anchor and less with the
    other anchors (CCMT/CFMT Memory, saccade latency Motor, KD Processing/Motor). A PC
    that loads broadly on time and count features and correlates highly with S is a
    general speed/efficiency factor. Otherwise "unresolved - discuss with Noam".
"""
import os
import sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import pearsonr, norm

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
from sdmt_decomposition import phase_b_features as pbf  # noqa: E402  (config, registry, mount patch)
import feature_pipeline as fp  # noqa: E402

GROUP = pbf.GROUP
N_PERM = 1000
N_BOOT = 1000
SALIENT = 0.40
ANCHOR_R = 0.30
SEED = pbf.RANDOM_SEED
ANCHORS = {"Memory": ["CCMT_Acc_Combined", "CFMT_Acc_Combined"], "Motor": ["saccade_latency_s_mean"],
           "Processing/Motor": ["KD_Total"]}
# variables kept out of the PCA, correlated with the PCs and used for colouring
EXTERNAL = ["score", "T_item_ms", "Age_Years", "CCMT_Acc_Combined", "CFMT_Acc_Combined", "KD_Total",
            "saccade_latency_s_mean", "Markov_PC1", "Markov_PC2", "Markov_PC3", "keyent_log_ratio",
            "time_Ttrial_search_mean", "time_Ttrial_rest_mean", "mean_typicality"]
EXT_LABEL = {"score": "S (score)", "T_item_ms": "90/S (ms per item)", "Age_Years": "age",
             "CCMT_Acc_Combined": "CCMT (flipped: higher = worse)", "CFMT_Acc_Combined": "CFMT (flipped)",
             "KD_Total": "KD total (s)", "saccade_latency_s_mean": "saccade latency",
             "Markov_PC1": "Markov PC1", "Markov_PC2": "Markov PC2", "Markov_PC3": "Markov PC3",
             "keyent_log_ratio": "key entry log(memory/proximity)", "time_Ttrial_search_mean": "search time",
             "time_Ttrial_rest_mean": "rest time", "mean_typicality": "typicality"}
COLOR_BY = ["group", "score", "Age_Years", "CCMT_Acc_Combined", "CFMT_Acc_Combined", "KD_Total",
            "saccade_latency_s_mean", "Markov_PC1", "Markov_PC2", "Markov_PC3", "keyent_log_ratio"]


# ---------------------------------------------------------------- core
def pca(X):
    """X: n x p standardized. Returns eigenvalues (desc), weights (p x p), loadings."""
    R = np.corrcoef(X, rowvar=False)
    ev, V = np.linalg.eigh(R)
    o = np.argsort(ev)[::-1]
    ev, V = ev[o], V[:, o]
    return ev, V, V * np.sqrt(np.clip(ev, 0, None))


def orient(V, L):
    """Largest-|loading| feature of each component positive."""
    s = np.sign(L[np.abs(L).argmax(0), np.arange(L.shape[1])])
    s[s == 0] = 1
    return V * s, L * s


def parallel_analysis(X, rng):
    n, p = X.shape
    perm = np.empty((N_PERM, p))
    for i in range(N_PERM):
        Xp = np.column_stack([rng.permutation(X[:, j]) for j in range(p)])
        perm[i] = np.sort(np.linalg.eigvalsh(np.corrcoef(Xp, rowvar=False)))[::-1]
    return np.percentile(perm, 95, axis=0), perm.mean(0)


def procrustes(Lb, L0):
    U, _, Vt = np.linalg.svd(Lb.T @ L0)
    return Lb @ (U @ Vt)


def tucker(a, b):
    return float(np.sum(a * b) / np.sqrt(np.sum(a ** 2) * np.sum(b ** 2)))


def match_congruence(L_ref, L_other):
    """Tucker's phi per reference component, matched to the other solution's component with
    the largest |phi| (sign-corrected). Returns [(ref_k, other_k, phi)]."""
    out, used = [], set()
    for k in range(L_ref.shape[1]):
        phis = [(abs(tucker(L_ref[:, k], L_other[:, j])), j) for j in range(L_other.shape[1]) if j not in used]
        if not phis:
            break
        _, j = max(phis)
        used.add(j)
        out.append((k, j, abs(tucker(L_ref[:, k], L_other[:, j]))))
    return out


def varimax(L, gamma=1.0, iters=100, tol=1e-6):
    p, k = L.shape
    R = np.eye(k)
    d = 0
    for _ in range(iters):
        Lr = L @ R
        u, s, vt = np.linalg.svd(L.T @ (Lr ** 3 - (gamma / p) * Lr @ np.diag(np.sum(Lr ** 2, 0))))
        R = u @ vt
        if s.sum() < d * (1 + tol):
            break
        d = s.sum()
    return L @ R


def congruence_label(phi):
    return "equivalent" if phi >= .95 else "fair" if phi >= .85 else "different"


def corr_ci(x, y):
    ok = x.notna() & y.notna()
    n = int(ok.sum())
    if n < 5:
        return np.nan, np.nan, np.nan, np.nan, n
    r, p = pearsonr(x[ok], y[ok])
    zr, se = np.arctanh(r), 1 / np.sqrt(n - 3)
    return r, np.tanh(zr - 1.96 * se), np.tanh(zr + 1.96 * se), p, n


# ---------------------------------------------------------------- one PCA version
def run_pca(z, feats, rng):
    d = z.dropna(subset=feats).reset_index(drop=True)
    X = d[feats].to_numpy(float)
    Xs = (X - X.mean(0)) / X.std(0, ddof=1)
    ev, V, L = pca(Xs)
    thr, perm_mean = parallel_analysis(Xs, rng)
    k = int(np.argmax(ev <= thr)) if (ev <= thr).any() else len(ev)
    k = max(k, 1)
    V, L = orient(V[:, :k], L[:, :k])
    scores = Xs @ V
    boots = np.empty((N_BOOT,) + L.shape)
    n = len(d)
    for b in range(N_BOOT):
        idx = rng.integers(0, n, n)
        Xb = Xs[idx]
        Xb = (Xb - Xb.mean(0)) / Xb.std(0, ddof=1)
        _, _, Lb = pca(Xb)
        boots[b] = procrustes(Lb[:, :k], L)
    lo, hi = np.percentile(boots, [2.5, 97.5], axis=0)
    return dict(d=d, feats=feats, ev=ev, thr=thr, k=k, V=V, L=L, scores=scores, lo=lo, hi=hi,
                mu=X.mean(0), sd=X.std(0, ddof=1))


def loading_table(res, extra_cols=None):
    rows = []
    for i, f in enumerate(res["feats"]):
        for k in range(res["k"]):
            rows.append({"feature": f, "domain": pbf.FEAT[f]["domain"], "PC": f"PC{k + 1}",
                         "weight": res["V"][i, k], "loading": res["L"][i, k], "ci_low": res["lo"][i, k],
                         "ci_high": res["hi"][i, k], "salient": abs(res["L"][i, k]) >= SALIENT,
                         "unstable_ci_crosses_0": res["lo"][i, k] < 0 < res["hi"][i, k]})
    return pd.DataFrame(rows)


def name_pcs(res, corr_tab):
    out = []
    for k in range(res["k"]):
        pc = f"PC{k + 1}"
        L = res["L"][:, k]
        sal = [f for f, l in zip(res["feats"], L) if abs(l) >= SALIENT]
        doms = {}
        for f in sal:
            for part in pbf.FEAT[f]["domain"].replace("IP", "Processing").split("+"):
                doms[part] = doms.get(part, 0) + 1 / len(pbf.FEAT[f]["domain"].split("+"))
        c = corr_tab[corr_tab["PC"] == pc].set_index("variable")["r"]
        anchor_r = {a: max(abs(c.get(v, np.nan)) for v in vs) if any(v in c for v in vs) else np.nan
                    for a, vs in ANCHORS.items()}
        r_s = c.get("score", np.nan)
        top_dom = max(doms, key=doms.get) if doms else None
        share = doms[top_dom] / sum(doms.values()) if doms else 0
        dom_anchor = {"Memory": "Memory", "Motor": "Motor", "Processing": "Processing/Motor"}.get(top_dom)
        ok_anchor = (dom_anchor is not None and anchor_r.get(dom_anchor, 0) >= ANCHOR_R and
                     all(anchor_r[dom_anchor] > v for a, v in anchor_r.items() if a != dom_anchor and pd.notna(v)))
        broad = len(sal) >= 0.6 * len(res["feats"])
        if broad and abs(r_s) >= 0.5:
            name = "general speed/efficiency factor"
        elif share > 0.5 and ok_anchor:
            name = top_dom
        else:
            name = "unresolved - discuss with Noam"
        out.append({"PC": pc, "n_salient": len(sal), "salient_features": ", ".join(pbf.PRETTY[f] for f in sal),
                    "top_domain": top_dom, "top_domain_share_of_salient": share,
                    **{f"max|r| {a}": v for a, v in anchor_r.items()}, "r_with_S": r_s, "name": name})
    return pd.DataFrame(out)


# ---------------------------------------------------------------- figures
def fig_scree(res, z, path, title):
    p = len(res["ev"])
    fig, ax = plt.subplots(figsize=(7, 4.5))
    x = np.arange(1, p + 1)
    ax.plot(x, res["ev"], "o-", color="#0072B2", label="observed eigenvalue")
    ax.plot(x, res["thr"], "s--", color="#D55E00", ms=4, label="parallel analysis, 95th percentile")
    ax.axvline(res["k"] + 0.5, color="grey", lw=0.8, ls=":")
    ax.set_xlabel("component")
    ax.set_ylabel("eigenvalue")
    ax2 = ax.twinx()
    ax2.plot(x, 100 * np.cumsum(res["ev"]) / p, color="#009E73", lw=1, alpha=0.8, label="cumulative % variance")
    ax2.set_ylabel("cumulative % variance", color="#009E73")
    ax2.set_ylim(0, 105)
    ax2.grid(False)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=8, loc="center right")
    ax.set_title(f"{title}: {res['k']} component(s) retained", fontsize=10)
    ax.set_xticks(x)
    fp.annotate_demographics(fp.demographics_text(res["d"]), on_figure=True)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def fig_loadings(L, feats, lo, hi, path, title, demo_df, ncol_label="PC"):
    df = pd.DataFrame(L, index=[pbf.PRETTY[f] for f in feats],
                      columns=[f"{ncol_label}{k + 1}" for k in range(L.shape[1])])
    annot = df.copy().astype(object)
    for i in range(L.shape[0]):
        for k in range(L.shape[1]):
            unstable = lo is not None and lo[i, k] < 0 < hi[i, k]
            annot.iloc[i, k] = f"{L[i, k]:.2f}{'' if not unstable else '†'}"
    fig, ax = plt.subplots(figsize=(1.3 * L.shape[1] + 4, 0.42 * len(feats) + 1.6))
    sns.heatmap(df, cmap="RdBu_r", vmin=-1, vmax=1, center=0, annot=annot, fmt="", annot_kws={"size": 8},
                cbar_kws={"label": "loading (r with component)"}, ax=ax, linewidths=0.5, linecolor="white")
    for i in range(L.shape[0]):
        for k in range(L.shape[1]):
            if abs(L[i, k]) >= SALIENT:
                ax.add_patch(plt.Rectangle((k, i), 1, 1, fill=False, ec="k", lw=1.5))
    pbf._label_colors(ax)
    ax.set_title(f"{title}\nboxed = |loading| >= {SALIENT}" + ("; † = bootstrap CI crosses 0" if lo is not None
                                                              else ""), fontsize=9)
    fig.tight_layout(rect=(0, 0.05, 0.85, 1))
    pbf._domain_legend(fig, {pbf.FEAT[f]["domain"] for f in feats})
    fp.annotate_demographics(fp.demographics_text(demo_df), on_figure=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def fig_scores(res, sc, path):
    k = res["k"]
    pairs = [(0, 1), (0, 2), (1, 2)][: {1: 0, 2: 1}.get(k, 3)]
    if not pairs:
        return
    fig, axes = plt.subplots(len(COLOR_BY), len(pairs), figsize=(3.6 * len(pairs), 3.1 * len(COLOR_BY)),
                             squeeze=False)
    for r, var in enumerate(COLOR_BY):
        for c, (a, b) in enumerate(pairs):
            ax = axes[r, c]
            if var == "group":
                for g, col in zip(pbf.GROUP_ORDER, ["#0072B2", "#D55E00"]):
                    m = sc[GROUP] == g
                    ax.scatter(sc.loc[m, f"PC{a + 1}"], sc.loc[m, f"PC{b + 1}"], s=12, color=col, label=g,
                               edgecolor="k", lw=0.2)
                ax.legend(fontsize=7)
            else:
                m = sc[var].notna()
                ax.scatter(sc.loc[~m, f"PC{a + 1}"], sc.loc[~m, f"PC{b + 1}"], s=8, color="lightgrey")
                s = ax.scatter(sc.loc[m, f"PC{a + 1}"], sc.loc[m, f"PC{b + 1}"], c=sc.loc[m, var], s=12,
                               cmap="viridis", edgecolor="k", lw=0.2)
                plt.colorbar(s, ax=ax, fraction=0.046)
            ax.set_xlabel(f"PC{a + 1}", fontsize=8)
            ax.set_ylabel(f"PC{b + 1}", fontsize=8)
            ax.tick_params(labelsize=6)
            if c == 0:
                ax.set_title(f"colour: {EXT_LABEL.get(var, var)} (n = {int(sc[var].notna().sum())})", fontsize=8,
                             loc="left")
    fp.annotate_demographics(fp.demographics_text(sc), on_figure=True)
    fig.tight_layout(rect=(0, 0.02, 1, 1))
    fig.savefig(path, dpi=110, bbox_inches="tight")
    plt.close(fig)


def fig_ext_corr(tab, k, sc, path):
    piv = tab.pivot(index="variable", columns="PC", values="r").reindex(EXTERNAL)
    ann = tab.assign(a=tab.apply(lambda r: f"{r['r']:.2f}\n[{r['ci_low']:.2f},{r['ci_high']:.2f}]\nn={r['n']}",
                                 axis=1)).pivot(index="variable", columns="PC", values="a").reindex(EXTERNAL)
    fig, ax = plt.subplots(figsize=(2.0 * k + 4, 0.62 * len(EXTERNAL) + 1.4))
    sns.heatmap(piv.rename(index=EXT_LABEL), cmap="RdBu_r", vmin=-1, vmax=1, center=0, annot=ann.to_numpy(),
                fmt="", annot_kws={"size": 6.5}, cbar_kws={"label": "Pearson r"}, ax=ax)
    ax.set_title("PC scores vs variables kept out of the PCA (r, 95% CI, pairwise n)", fontsize=9)
    ax.set_ylabel("")
    fp.annotate_demographics(fp.demographics_text(sc), on_figure=True)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------- per report version
def run_mode(mode):
    rng = np.random.default_rng(SEED)
    base = os.path.join(pbf.OUT_DIR, mode)
    tab, figd = os.path.join(base, "tables"), os.path.join(base, "figures")
    z = pd.read_csv(os.path.join(tab, "participant_z_features.csv"))
    z["keyent_log_ratio"] = np.log((z["keyent_memory_pct_mean"] + 0.5) / (z["keyent_proximity_pct_mean"] + 0.5))
    f_no = pd.read_csv(os.path.join(tab, "s2_pca_features_without_cv.csv"))["feature"].tolist()
    f_cv = pd.read_csv(os.path.join(tab, "s2_pca_features_with_cv.csv"))["feature"].tolist()

    main = run_pca(z, f_no, rng)
    cvv = run_pca(z, f_cv, rng)
    k = main["k"]
    pcs = [f"PC{i + 1}" for i in range(k)]
    sc = main["d"].copy()
    sc[pcs] = main["scores"]

    # tables: eigen, loadings, external correlations, naming
    p = len(main["ev"])
    pd.DataFrame({"component": np.arange(1, p + 1), "eigenvalue": main["ev"], "pa_95th": main["thr"],
                  "pct_variance": 100 * main["ev"] / p, "cum_pct": 100 * np.cumsum(main["ev"]) / p,
                  "retained": np.arange(1, p + 1) <= k}).to_csv(os.path.join(tab, "s3_eigenvalues.csv"), index=False)
    lt = loading_table(main)
    lt.to_csv(os.path.join(tab, "s3_loadings_weights.csv"), index=False)
    rows = []
    for v in EXTERNAL:
        for pc in pcs:
            r, lo, hi, pv, n = corr_ci(sc[pc], sc[v])
            rows.append({"variable": v, "PC": pc, "r": r, "ci_low": lo, "ci_high": hi, "p": pv, "n": n})
    ext = pd.DataFrame(rows)
    ext.to_csv(os.path.join(tab, "s3_pc_external_correlations.csv"), index=False)
    names = name_pcs(main, ext)
    names.to_csv(os.path.join(tab, "s3_pc_naming.csv"), index=False)
    sc.to_csv(os.path.join(tab, "s3_pc_scores.csv"), index=False)

    # sensitivity (a): with vs without CV, on the shared features
    shared = [f_cv.index(f) for f in f_no]
    sens = [{"comparison": "with CV vs without CV (shared features)", "PC": f"PC{a + 1}",
             "matched_to": f"PC{b + 1}", "tucker_phi": phi, "verdict": congruence_label(phi),
             "k_other": cvv["k"]} for a, b, phi in match_congruence(main["L"], cvv["L"][shared])]
    # sensitivity (b): HC-only (MS projected) and MS-only vs pooled, k components each
    sub = {}
    for g in pbf.GROUP_ORDER:
        dg = main["d"][main["d"][GROUP] == g]
        Xg = dg[f_no].to_numpy(float)
        Xgs = (Xg - Xg.mean(0)) / Xg.std(0, ddof=1)
        evg, Vg, Lg = pca(Xgs)
        Vg, Lg = orient(Vg[:, :k], Lg[:, :k])
        sub[g] = (evg, Vg, Lg, Xg.mean(0), Xg.std(0, ddof=1))
        for a, b, phi in match_congruence(main["L"], Lg):
            sens.append({"comparison": f"{g}-only PCA vs pooled", "PC": f"PC{a + 1}", "matched_to": f"PC{b + 1}",
                         "tucker_phi": phi, "verdict": congruence_label(phi), "k_other": k})
        # PC1 and PC2 have close eigenvalues, so their order/orientation within the shared
        # subspace is poorly determined; also compare after an orthogonal Procrustes rotation
        # of the group solution onto the pooled one (same k-dimensional space, best alignment)
        Lg_rot = procrustes(Lg, main["L"])
        for kk in range(k):
            phi = abs(tucker(main["L"][:, kk], Lg_rot[:, kk]))
            sens.append({"comparison": f"{g}-only PCA vs pooled, after Procrustes rotation", "PC": f"PC{kk + 1}",
                         "matched_to": f"PC{kk + 1}", "tucker_phi": phi, "verdict": congruence_label(phi),
                         "k_other": k})
    a, b = sub["HC"][2], sub["MS"][2]
    for x, y, phi in match_congruence(a, b):
        sens.append({"comparison": "HC-only vs MS-only PCA", "PC": f"HC PC{x + 1}", "matched_to": f"MS PC{y + 1}",
                     "tucker_phi": phi, "verdict": congruence_label(phi), "k_other": k})
    sens = pd.DataFrame(sens)
    sens.to_csv(os.path.join(tab, "s3_sensitivity_congruence.csv"), index=False)
    # MS projected into the HC solution: variance of MS scores per HC component
    evh, Vh, Lh, muh, sdh = sub["HC"]
    ms = main["d"][main["d"][GROUP] == "MS"][f_no].to_numpy(float)
    ms_scores = ((ms - muh) / sdh) @ Vh
    proj = pd.DataFrame({"HC_component": [f"PC{i + 1}" for i in range(k)], "HC_eigenvalue": evh[:k],
                         "MS_projected_mean": ms_scores.mean(0), "MS_projected_var": ms_scores.var(0, ddof=1)})
    proj.to_csv(os.path.join(tab, "s3_ms_projected_into_hc.csv"), index=False)
    vm = varimax(main["L"]) if k >= 2 else None
    if vm is not None:
        _, vm = orient(np.eye(*vm.shape), vm)
        pd.DataFrame(vm, index=f_no, columns=[f"RC{i + 1}" for i in range(k)]).to_csv(
            os.path.join(tab, "s3_varimax_loadings.csv"))

    # figures
    fig_scree(main, z, os.path.join(figd, "s3_scree_parallel_analysis.png"), "Without CV")
    fig_scree(cvv, z, os.path.join(figd, "s3_scree_parallel_analysis_with_cv.png"), "With CV")
    fig_loadings(main["L"], f_no, main["lo"], main["hi"], os.path.join(figd, "s3_loadings.png"),
                 f"Unrotated loadings (N = {len(main['d'])})", main["d"])
    fig_loadings(cvv["L"], f_cv, cvv["lo"], cvv["hi"], os.path.join(figd, "s3_loadings_with_cv.png"),
                 f"Unrotated loadings, with CV features (N = {len(cvv['d'])})", cvv["d"])
    if vm is not None:
        fig_loadings(vm, f_no, None, None, os.path.join(figd, "s3_loadings_varimax.png"),
                     "Varimax-rotated loadings (secondary view; rotated components are not strict PCs)", main["d"], "RC")
    fig_scores(main, sc, os.path.join(figd, "s3_score_plots.png"))
    fig_ext_corr(ext, k, sc, os.path.join(figd, "s3_pc_external_correlations.png"))
    return dict(main=main, cvv=cvv, lt=lt, ext=ext, names=names, sens=sens, proj=proj, vm=vm, sc=sc)


def main():
    pd.set_option("display.width", 250)
    for mode in pbf.MODES:
        r = run_mode(mode)
        m = r["main"]
        print(f"\n===== {mode}: N = {len(m['d'])}, k = {m['k']} (with CV: k = {r['cvv']['k']}, N = {len(r['cvv']['d'])})")
        print("eigen:", np.round(m["ev"][:5], 2), "PA95:", np.round(m["thr"][:5], 2),
              "cum%:", np.round(100 * np.cumsum(m["ev"])[:m['k']] / len(m["ev"]), 1))
        print(r["lt"].pivot(index="feature", columns="PC", values="loading").round(2).to_string())
        print("unstable:", r["lt"][r["lt"]["unstable_ci_crosses_0"] & r["lt"]["salient"]][["feature", "PC"]].values.tolist())
        print(r["ext"].pivot(index="variable", columns="PC", values="r").round(2).to_string())
        print(r["names"].round(2).to_string(index=False))
        print(r["sens"].round(3).to_string(index=False))
        print(r["proj"].round(2).to_string(index=False))
        if r["vm"] is not None:
            print(pd.DataFrame(r["vm"], index=m["feats"]).round(2).to_string())


if __name__ == "__main__":
    main()
