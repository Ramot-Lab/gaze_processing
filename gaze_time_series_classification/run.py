"""
Single entry point: MS vs HC from raw gaze (see README.md).

    python -m gaze_time_series_classification.run --dry-run         # 10 participants
    python -m gaze_time_series_classification.run                   # full run
    options: --skip-inception, --method model_based, --date 11_11_26 (Stage 1 run; defaults in config.py)
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd

from gaze_time_series_classification import config as cfg
from gaze_time_series_classification import data, evaluate, models


class _Tee:
    """Console + log file(s); a log on the share that becomes unavailable is skipped, the
    local copy keeps everything."""
    def __init__(self, stream, paths):
        self.stream, self.files = stream, []
        for p in paths:
            try:
                self.files.append(open(p, "a"))
            except OSError:
                pass

    def write(self, s):
        self.stream.write(s)
        for f in list(self.files):
            try:
                f.write(s)
                f.flush()
            except OSError:
                self.files.remove(f)

    def flush(self):
        self.stream.flush()


def writable_out(out, dry_run):
    """The share output folder if it can be written now, else the local fallback."""
    try:
        os.makedirs(out, exist_ok=True)
        probe = os.path.join(out, ".write_probe")
        open(probe, "w").close()
        os.remove(probe)
        return out
    except OSError:
        fallback = cfg.local_dir("results_fallback", dry_run)
        print(f"WARNING: {out} not writable (share down?) - saving results to {fallback}")
        return fallback


def window_counts(windows, participants):
    per_p = windows.groupby("participant").size().rename("n_windows")
    per_p = participants.set_index("participant")[["label"]].join(per_p).fillna({"n_windows": 0})
    per_p["group"] = per_p["label"].map(cfg.GROUP_NAME)
    per_group = per_p.groupby("group")["n_windows"].agg(n_participants="size", total="sum", mean="mean",
                                                        median="median", min="min", max="max")
    return per_p.reset_index(), per_group.reset_index()


def demographics_text(cov):
    n_hc, n_ms = int((cov["label"] == 0).sum()), int((cov["label"] == 1).sum())
    n_f, n_m = int((cov["sex"] == "F").sum()), int((cov["sex"] == "M").sum())
    unknown = len(cov) - n_f - n_m
    return (f"N={len(cov)} (HC={n_hc}, pwMS={n_ms})\nSex: F={n_f}, M={n_m}"
            + (f", unknown={unknown}" if unknown else ""))


def plot_rocs(curves, labels, demo, out_path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import roc_curve
    fig, ax = plt.subplots(figsize=(7.5, 7))
    for name, (scores, auc_value) in curves.items():
        ok = ~np.isnan(scores)
        fpr, tpr, _ = roc_curve(labels[ok], scores[ok])
        style = "-" if name in ("MiniRocket", "InceptionTime") else "--"
        ax.plot(fpr, tpr, style, lw=2 if style == "-" else 1.4, label=f"{name} (AUC={auc_value:.2f})")
    ax.plot([0, 1], [0, 1], ":", color="grey", lw=1)
    ax.set_xlabel("False positive rate (HC called MS)")
    ax.set_ylabel("True positive rate (MS called MS)")
    ax.set_title("MS vs HC - participant-level out-of-fold ROC\n(scores averaged over CV repeats)")
    ax.legend(loc="lower right", fontsize=9)
    ax.text(0.02, 0.98, demo, transform=ax.transAxes, va="top", fontsize=9,
            bbox=dict(facecolor="white", alpha=0.8, edgecolor="grey"))
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main(dry_run=False, skip_inception=False):
    out = cfg.output_dir(dry_run)
    try:
        os.makedirs(out, exist_ok=True)
    except OSError:
        pass
    local_log = os.path.join(cfg.local_dir("logs", dry_run), "run_log.txt")
    sys.stdout = _Tee(sys.__stdout__, [os.path.join(out, "run_log.txt"), local_log])
    t0 = time.time()
    n_rep = cfg.DRY_RUN_REPEATS if dry_run else cfg.OUTER_REPEATS
    n_perm = cfg.DRY_RUN_N_PERMUTATIONS if dry_run else cfg.N_PERMUTATIONS
    print(f"=== gaze time-series classification ({'DRY RUN' if dry_run else 'full run'}) ===\n"
          f"Stage 1: {cfg.stage1_dir()}\nOutput: {out}")

    # ---------------- data ----------------
    participants = data.list_participants()
    if dry_run:
        participants = pd.concat([g.sample(cfg.DRY_RUN_N_PER_GROUP, random_state=cfg.SEED)
                                  for _, g in participants.groupby("label")])
    participants = participants.sort_values(["label", "participant"]).reset_index(drop=True)
    print(f"Participants: {len(participants)} ({(participants.label == 0).sum()} HC, {(participants.label == 1).sum()} MS)")
    X, windows, rates = data.load_or_build_windows(participants, cfg.local_dir("cache", dry_run))
    ckpt_dir = cfg.local_dir("checkpoints", dry_run)
    windows["pidx"] = windows["participant"].map({p: i for i, p in enumerate(participants["participant"])})
    labels = participants["label"].to_numpy()

    per_p, per_group = window_counts(windows, participants)
    out = writable_out(out, dry_run)
    per_p.to_csv(os.path.join(out, "window_counts_per_participant.csv"), index=False)
    per_group.to_csv(os.path.join(out, "window_counts_per_group.csv"), index=False)
    print(f"Windows: {len(X)} x {X.shape[1]} channels x {X.shape[2]} samples (2 s at {cfg.TARGET_RATE_HZ} Hz)")
    print(per_group.to_string(index=False))
    if (per_p["n_windows"] == 0).any():
        print(f"WARNING: participants with no usable windows: {per_p.loc[per_p.n_windows == 0, 'participant'].tolist()}")

    cov = data.participant_covariates(participants, rates)
    demo = demographics_text(cov)
    splits = evaluate.make_splits(labels, n_rep)
    perm = evaluate.permuted_labels(labels, n_perm)
    print(f"CV: {cfg.OUTER_FOLDS}-fold x {n_rep} repeats (inner {cfg.INNER_FOLDS}-fold), {n_perm} permutations")

    if dry_run:  # the closed-form ridge must reproduce sklearn's RidgeClassifier
        tr = np.flatnonzero(np.isin(windows["pidx"], splits[0][2]))[:2000]
        F, _ = models.minirocket_features(X[tr], X[tr[:5]], seed=cfg.SEED)
        w = 1.0 / windows.groupby("pidx")["pidx"].transform("size").to_numpy()[tr]
        diff, scale = models.check_ridge_matches_sklearn(F, w, labels[windows["pidx"].to_numpy()[tr]])
        print(f"Ridge check vs sklearn RidgeClassifier: max |diff| = {diff:.2e} (decision scale {scale:.2f})")

    results, oof_cols, null_aucs, timings = {}, {}, {}, {}

    # ---------------- MiniRocket ----------------
    t = time.time()
    mr_oof, mr_null, alphas = evaluate.run_minirocket(X, windows, labels, splits, perm, ckpt_dir)
    timings["MiniRocket"] = time.time() - t
    alphas.to_csv(os.path.join(out, "minirocket_chosen_alpha.csv"), index=False)
    results["MiniRocket"], null_aucs["MiniRocket"] = mr_oof, mr_null
    print(f"MiniRocket done in {timings['MiniRocket'] / 60:.1f} min")

    # ---------------- InceptionTime ----------------
    if not skip_inception:
        t = time.time()
        inc_rep = 1 if dry_run else min(cfg.INCEPTION_REPEATS, n_rep)
        if dry_run:  # timing probe, not a result
            cfg.INCEPTION_MAX_EPOCHS, cfg.INCEPTION_N_ENSEMBLE = 3, 1
        results["InceptionTime"] = evaluate.run_inception(X, windows, labels, splits, inc_rep, ckpt_dir)
        timings["InceptionTime"] = time.time() - t
        null_aucs["InceptionTime"] = np.array([])  # see README_results: refitting it 1,000x is not feasible
        print(f"InceptionTime done in {timings['InceptionTime'] / 60:.1f} min")

    # ---------------- baselines ----------------
    for name, cols in (("Baseline: SDMT score", ["sdmt"]), ("Baseline: missing-data rate", ["missing_rate"]),
                       ("Baseline: age + sex", ["age", "female"])):
        t = time.time()
        results[name], null_aucs[name] = evaluate.run_baseline(cov[cols].to_numpy(float), labels, splits, perm)
        timings[name] = time.time() - t

    # ---------------- results table ----------------
    out = writable_out(out, dry_run)  # re-check: the share may have dropped during the run
    rows, curves = [], {}
    for name, oof in results.items():
        mean_score = np.nanmean(oof, axis=1)
        per_rep = [evaluate.auc(oof[:, r], labels) for r in range(oof.shape[1]) if not np.isnan(oof[:, r]).any()]
        a = evaluate.auc(mean_score, labels)
        lo, hi = evaluate.bootstrap_auc_ci(mean_score, labels)
        p = evaluate.permutation_p(per_rep[0], null_aucs[name]) if len(null_aucs[name]) else np.nan
        rows.append({"model": name, "AUC": a, "CI95_low": lo, "CI95_high": hi,
                     "AUC_mean_over_repeats": np.mean(per_rep), "AUC_sd_over_repeats": np.std(per_rep),
                     "n_repeats": len(per_rep), "AUC_repeat0": per_rep[0], "permutation_p": p,
                     "n_permutations": len(null_aucs[name]), "minutes": timings[name] / 60})
        curves[name] = (mean_score, a)
        oof_cols[name] = mean_score
    table = pd.DataFrame(rows)
    table.to_csv(os.path.join(out, "results_table.csv"), index=False)
    print("\n" + table.round(3).to_string(index=False))
    for name, null in null_aucs.items():
        if len(null):
            np.save(os.path.join(out, f"null_aucs_{name.split(':')[-1].strip().replace(' ', '_').replace('+', 'plus')}.npy"), null)

    # ---------------- incremental value over SDMT ----------------
    inc_rows = []
    for name in ("MiniRocket", "InceptionTime"):
        if name in oof_cols:
            inc_rows.append({"gaze_model": name, **evaluate.incremental_value(labels, cov["sdmt"].to_numpy(float),
                                                                             oof_cols[name])})
    pd.DataFrame(inc_rows).to_csv(os.path.join(out, "incremental_value_vs_SDMT.csv"), index=False)
    print("\n" + pd.DataFrame(inc_rows).round(4).to_string(index=False))

    # ---------------- predictions + ROC ----------------
    preds = cov.copy()
    preds["group"] = preds["label"].map(cfg.GROUP_NAME)
    for name, s in oof_cols.items():
        preds[f"score_{name}"] = s
    for r in range(results["MiniRocket"].shape[1]):
        preds[f"MiniRocket_repeat{r}"] = results["MiniRocket"][:, r]
    preds = preds.merge(per_p[["participant", "n_windows"]], on="participant", how="left")
    preds.to_csv(os.path.join(out, "oof_participant_predictions.csv"), index=False)
    plot_rocs(curves, labels, demo, os.path.join(out, "roc_all_models.png"))

    with open(os.path.join(out, "run_settings.json"), "w") as f:
        json.dump({k: getattr(cfg, k) for k in dir(cfg) if k.isupper()} | {"dry_run": dry_run,
                  "n_repeats": n_rep, "n_permutations": n_perm}, f, indent=1, default=str)
    print(f"\nDone in {(time.time() - t0) / 60:.1f} min. Outputs: {out}")
    sys.stdout = sys.__stdout__


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--skip-inception", action="store_true")
    ap.add_argument("--method", default=cfg.ANNOTATION_METHOD)
    ap.add_argument("--date", default=cfg.STAGE1_DATE, help="Stage 1 date (SDMT_annotated_gaze_<date>_...)")
    ap.add_argument("--out", default=None, help="results folder (default: the Stage 1 date folder)")
    a = ap.parse_args()
    cfg.ANNOTATION_METHOD, cfg.STAGE1_DATE, cfg.OUTPUT_ROOT = a.method, a.date, a.out
    main(dry_run=a.dry_run, skip_inception=a.skip_inception)
