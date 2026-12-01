"""
Phase B, Section 5: functional form, linear vs GAM (Noam, 2026-11-29). Runs
phase_b_gam.R (mgcv) on the Section 4 axis scores of each report version, then summarises
the cross-validation and draws the partial-effect plots. Interpretation rules (Wood 2017):
edf ~ 1 = linear; edf clearly > 1 AND a CV gain larger than the SD of the CV error across
repeats = nonlinear. With N ~ 120-130, "no evidence of nonlinearity" is not evidence of
linearity.
"""
import os
import subprocess
import sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
from sdmt_decomposition import phase_b_features as pbf  # noqa: E402
from sdmt_decomposition.phase_b_axes import AXES, AXIS_COLORS  # noqa: E402
import feature_pipeline as fp  # noqa: E402

R_SCRIPT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "phase_b_gam.R")
MODEL_LABEL = {"a": "(a) 90/S, linear", "b": "(b) 90/S, GAM", "c": "(c) S, linear", "d": "(d) S, GAM (added check)"}
EDF_LINEAR = 1.5


def run_mode(mode):
    tab = os.path.join(pbf.OUT_DIR, mode, "tables")
    figd = os.path.join(pbf.OUT_DIR, mode, "figures")
    ax = pd.read_csv(os.path.join(tab, "s4_axis_scores.csv"))
    d = ax.dropna(subset=AXES + ["T_item_ms", "score"])[["participant", pbf.GROUP, "Gender", *AXES, "T_item_ms",
                                                        "score"]]
    inp = os.path.join(tab, "s5_model_input.csv")
    d.to_csv(inp, index=False)
    subprocess.run(["Rscript", R_SCRIPT, inp, tab, str(pbf.RANDOM_SEED)], check=True, capture_output=True)
    cv = pd.read_csv(os.path.join(tab, "s5_cv_results.csv"))
    summ = cv.groupby(["model", "outcome"]).agg(cv_rmse_mean=("rmse", "mean"), cv_rmse_sd=("rmse", "std"),
                                                cv_r2_mean=("r2", "mean"), cv_r2_sd=("r2", "std")).reset_index()
    summ["label"] = summ["model"].map(MODEL_LABEL)
    summ["n"] = len(d)
    # paired differences per repeat (same folds): GAM minus linear
    piv = cv.pivot(index="repeat_", columns="model", values="rmse")
    pr2 = cv.pivot(index="repeat_", columns="model", values="r2")
    comp = pd.DataFrame([
        {"comparison": "GAM vs linear, 90/S (b - a)", "delta_rmse_mean": (piv["b"] - piv["a"]).mean(),
         "delta_rmse_sd": (piv["b"] - piv["a"]).std(), "sd_cv_rmse_linear": piv["a"].std(),
         "delta_r2_mean": (pr2["b"] - pr2["a"]).mean()},
        {"comparison": "GAM vs linear, S (d - c)", "delta_rmse_mean": (piv["d"] - piv["c"]).mean(),
         "delta_rmse_sd": (piv["d"] - piv["c"]).std(), "sd_cv_rmse_linear": piv["c"].std(),
         "delta_r2_mean": (pr2["d"] - pr2["c"]).mean()},
        {"comparison": "90/S linear vs S linear, CV-R2 (a - c)", "delta_rmse_mean": np.nan, "delta_rmse_sd": np.nan,
         "sd_cv_rmse_linear": np.nan, "delta_r2_mean": (pr2["a"] - pr2["c"]).mean(),
         "delta_r2_sd": (pr2["a"] - pr2["c"]).std()}])
    summ.to_csv(os.path.join(tab, "s5_cv_summary.csv"), index=False)
    comp.to_csv(os.path.join(tab, "s5_model_comparisons.csv"), index=False)
    st = pd.read_csv(os.path.join(tab, "s5_gam_smooth_terms.csv"))
    pe = pd.read_csv(os.path.join(tab, "s5_partial_effects.csv"))

    fig, axes = plt.subplots(2, 3, figsize=(12, 7))
    for i, (m, lab) in enumerate([("b", "90/S (ms per item)"), ("d", "S (symbols)")]):
        for j, a in enumerate(AXES):
            ax_ = axes[i, j]
            p = pe[(pe["model"] == m) & (pe["axis"] == a)]
            ax_.plot(p["x"], p["fit"], color=AXIS_COLORS[a], lw=2)
            ax_.fill_between(p["x"], p["fit"] - 1.96 * p["se"], p["fit"] + 1.96 * p["se"], color=AXIS_COLORS[a],
                             alpha=0.25)
            ax_.axhline(0, color="k", lw=0.5)
            ax_.plot(d[a], np.full(len(d), ax_.get_ylim()[0]), "|", color="k", alpha=0.4, ms=6)
            s = st[(st["model"] == m) & (st["term"] == f"s({a})")].iloc[0]
            ax_.set_title(f"{lab}: s({a})  edf = {s['edf']:.2f}, p = {s['p']:.3g}", fontsize=9)
            ax_.set_xlabel(f"{a} axis (z vs HC, higher = worse)", fontsize=8)
            ax_.set_ylabel("partial effect", fontsize=8)
    fp.annotate_demographics(fp.demographics_text(d), on_figure=True)
    fig.suptitle("GAM partial effects with 95% bands (rug = participants); edf ~ 1 means linear", fontsize=10)
    fig.tight_layout(rect=(0, 0.05, 1, 0.95))
    fig.savefig(os.path.join(figd, "s5_partial_effects.png"), dpi=150, bbox_inches="tight")
    plt.close(fig)

    fig, ax_ = plt.subplots(1, 2, figsize=(10, 3.8))
    for k, (metric, lab) in enumerate([("r2", "CV-R²"), ("rmse", "CV-RMSE")]):
        for i, m in enumerate("abcd"):
            v = cv.loc[cv["model"] == m, metric]
            ax_[k].scatter(np.full(len(v), i) + np.random.default_rng(i).uniform(-.12, .12, len(v)), v, s=10,
                           color=["#0072B2", "#56B4E9", "#D55E00", "#E69F00"][i])
            ax_[k].errorbar(i, v.mean(), yerr=v.std(), fmt="s", color="k", capsize=4)
        ax_[k].set_xticks(range(4), [MODEL_LABEL[m] for m in "abcd"], rotation=25, ha="right", fontsize=8)
        ax_[k].set_ylabel(lab + (" (own units: ms for 90/S, symbols for S)" if metric == "rmse" else ""), fontsize=8)
    fp.annotate_demographics(fp.demographics_text(d), on_figure=True)
    fig.suptitle("10-fold CV x 20 repeats (dots = repeats, black = mean +- SD)", fontsize=10)
    fig.tight_layout(rect=(0, 0.08, 1, 0.93))
    fig.savefig(os.path.join(figd, "s5_cv_comparison.png"), dpi=150, bbox_inches="tight")
    plt.close(fig)
    return summ, comp, st


def main():
    pd.set_option("display.width", 250)
    for mode in pbf.MODES:
        summ, comp, st = run_mode(mode)
        print(f"\n===== {mode}")
        print(summ.round(3).to_string(index=False))
        print(comp.round(3).to_string(index=False))
        print(st[["model", "term", "edf", "F", "p", "dev_expl"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
