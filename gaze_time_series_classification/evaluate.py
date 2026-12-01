"""
Cross-validation, baselines and statistics. Everything is evaluated at the PARTICIPANT
level: all of a participant's windows stay in one fold, a participant's score is the mean
over their windows, and AUCs are computed over participants (Varoquaux, 2018, NeuroImage
180:68-77: small-sample decoding needs participant-level, repeated CV and its spread).

Splits: outer StratifiedKFold(5) over participants, repeated 10 times; inner
StratifiedKFold(3) over the outer-training participants for tuning. Models and baselines
use the identical outer splits.

Permutation null: labels are shuffled across participants (each participant keeps all
their windows) and the WHOLE model is refit - inner tuning included - on the first
repeat's splits; p = (1 + #{null AUC >= observed}) / (1 + n_permutations), the observed
AUC being the same first-repeat AUC (Ojala & Garriga, 2010, JMLR 11:1833-63).
"""
import numpy as np
import pandas as pd
from scipy import sparse, stats
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold

from gaze_time_series_classification import config as cfg
from gaze_time_series_classification import models


# ============================================================
# Splits and participant aggregation
# ============================================================
def make_splits(labels, n_repeats, seed=cfg.SEED):
    """[(repeat, fold, train_participant_idx, test_participant_idx), ...]"""
    rskf = RepeatedStratifiedKFold(n_splits=cfg.OUTER_FOLDS, n_repeats=n_repeats, random_state=seed)
    return [(i // cfg.OUTER_FOLDS, i % cfg.OUTER_FOLDS, tr, te)
            for i, (tr, te) in enumerate(rskf.split(np.zeros(len(labels)), labels))]


def permuted_labels(labels, n_perm, seed=cfg.SEED):
    rng = np.random.default_rng(seed + 1)
    return np.array([rng.permutation(labels) for _ in range(n_perm)]).reshape(n_perm, len(labels))


def mean_by_participant(win_part, values, part_idx):
    """values [n_windows, k] -> [len(part_idx), k] mean per participant (in part_idx order)."""
    pos = {p: i for i, p in enumerate(part_idx)}
    rows = np.array([pos[p] for p in win_part])
    M = sparse.csr_matrix((np.ones(len(rows)), (rows, np.arange(len(rows)))), shape=(len(part_idx), len(rows)))
    counts = np.asarray(M.sum(axis=1)).ravel()
    return (M @ values) / counts[:, None]


def auc_columns(scores, labels):
    """AUC per column. scores [n, k]; labels [n] or [n, k] (0/1); NaN for a one-group column."""
    scores = np.asarray(scores, float)
    labels = np.broadcast_to(np.asarray(labels).reshape(len(scores), -1), scores.shape)
    ranks = stats.rankdata(scores, axis=0)
    n1 = labels.sum(axis=0)
    n0 = len(scores) - n1
    with np.errstate(invalid="ignore", divide="ignore"):
        return ((ranks * labels).sum(axis=0) - n1 * (n1 + 1) / 2) / (n1 * n0)


def auc(scores, labels):
    return float(auc_columns(np.asarray(scores)[:, None], np.asarray(labels))[0])


# ============================================================
# MiniRocket + ridge
# ============================================================
def run_minirocket(X, windows, labels, splits, perm, checkpoint_dir, log=print):
    """Returns (oof [n_participants, n_repeats] mean window decision value,
    null_aucs [n_perm] on repeat 0, chosen alpha per (repeat, fold)). Each finished fold
    is saved to checkpoint_dir and reused on a rerun (same splits/permutations)."""
    import os
    n_part = len(labels)
    win_part = windows["pidx"].to_numpy()
    n_win = np.bincount(win_part, minlength=n_part)
    # every participant weighs the same in total; scaled to a mean window weight of 1 so the
    # alpha grid means what it does in standard (unweighted) MiniRocket
    w_all = (1.0 / n_win[win_part]).astype(np.float64)
    w_all *= len(w_all) / w_all.sum()
    n_rep = max(s[0] for s in splits) + 1
    oof = np.full((n_part, n_rep), np.nan)
    null_scores = np.full((n_part, perm.shape[0]), np.nan)
    chosen = []

    for repeat, fold, tr_p, te_p in splits:
        ckpt = os.path.join(checkpoint_dir, f"minirocket_r{repeat}_f{fold}.npz")
        if os.path.exists(ckpt):
            z = np.load(ckpt)
            if np.array_equal(z["te_p"], te_p):
                oof[te_p, repeat] = z["pscore"][:, 0]
                if repeat == 0 and perm.shape[0]:
                    null_scores[te_p, :] = z["pscore"][:, 1:]
                chosen.append({"repeat": repeat, "fold": fold, "alpha": float(z["alpha"]),
                               "n_train_windows": int(z["n_tr"]), "n_test_windows": int(z["n_te"])})
                log(f"  MiniRocket repeat {repeat} fold {fold}: from checkpoint")
                continue
        lab_cols = labels[None, :] if repeat > 0 else np.vstack([labels[None, :], perm])  # [k, n_part]
        tr = np.flatnonzero(np.isin(win_part, tr_p))
        te = np.flatnonzero(np.isin(win_part, te_p))
        std = models.ChannelStandardizer().fit(X[tr])
        F_tr, F_te = models.minirocket_features(std.transform(X[tr]), std.transform(X[te]),
                                                seed=cfg.SEED + 100 * repeat + fold)
        Y_tr = models.signed_labels(lab_cols[:, win_part[tr]].T).astype(np.float32)  # [n_tr, k]
        w_tr = w_all[tr]

        # inner folds: stats per held-out block; training stats = sum of the other blocks
        inner = StratifiedKFold(cfg.INNER_FOLDS, shuffle=True, random_state=cfg.SEED + repeat * 10 + fold)
        blocks = []
        for _, va_local in inner.split(np.zeros(len(tr_p)), labels[tr_p]):
            va_p = tr_p[va_local]
            rows = np.flatnonzero(np.isin(win_part[tr], va_p))
            blocks.append((va_p, rows, models.RidgeStats(F_tr[rows], w_tr[rows], Y_tr[rows])))
        all_stats = [b[2] for b in blocks]
        buf = np.empty((F_tr.shape[1],) * 2, dtype=np.float64)  # one p x p work matrix per fold

        inner_auc = np.zeros((len(cfg.RIDGE_ALPHAS), lab_cols.shape[0]))
        for ai, alpha in enumerate(cfg.RIDGE_ALPHAS):
            for bi, (va_p, rows, st) in enumerate(blocks):
                coef, b = models.ridge_solve([s for j, s in enumerate(all_stats) if j != bi], alpha, buf)
                dec = F_tr[rows] @ coef + b
                pscore = mean_by_participant(win_part[tr][rows], dec, va_p)
                # a block with one group only (possible under permuted labels) counts as chance
                inner_auc[ai] += np.nan_to_num(auc_columns(pscore, lab_cols[:, va_p].T), nan=0.5) / len(blocks)
        # most regularized alpha among ties
        best = len(cfg.RIDGE_ALPHAS) - 1 - np.argmax(inner_auc[::-1], axis=0)

        dec_te = np.zeros((len(te), lab_cols.shape[0]))
        for ai in np.unique(best):
            cols = np.flatnonzero(best == ai)
            coef, b = models.ridge_solve(all_stats, cfg.RIDGE_ALPHAS[ai], buf)
            dec_te[:, cols] = F_te @ coef[:, cols] + b[cols]
        pscore = mean_by_participant(win_part[te], dec_te, te_p)
        oof[te_p, repeat] = pscore[:, 0]
        if repeat == 0 and perm.shape[0]:
            null_scores[te_p, :] = pscore[:, 1:]
        chosen.append({"repeat": repeat, "fold": fold, "alpha": cfg.RIDGE_ALPHAS[best[0]],
                       "n_train_windows": len(tr), "n_test_windows": len(te)})
        del buf, blocks, all_stats, F_tr, F_te
        np.savez(ckpt, te_p=te_p, pscore=pscore, alpha=cfg.RIDGE_ALPHAS[best[0]], n_tr=len(tr), n_te=len(te))
        log(f"  MiniRocket repeat {repeat} fold {fold}: alpha={cfg.RIDGE_ALPHAS[best[0]]:g}, "
            f"fold AUC={auc(pscore[:, 0], labels[te_p]):.3f}")

    null_aucs = auc_columns(null_scores, perm.T) if perm.shape[0] else np.array([])
    return oof, null_aucs, pd.DataFrame(chosen)


# ============================================================
# InceptionTime
# ============================================================
def run_inception(X, windows, labels, splits, n_repeats, checkpoint_dir, log=print):
    import os
    win_part = windows["pidx"].to_numpy()
    oof = np.full((len(labels), n_repeats), np.nan)
    for repeat, fold, tr_p, te_p in splits:
        if repeat >= n_repeats:
            continue
        ckpt = os.path.join(checkpoint_dir, f"inception_r{repeat}_f{fold}.npz")
        if os.path.exists(ckpt) and np.array_equal(np.load(ckpt)["te_p"], te_p):
            oof[te_p, repeat] = np.load(ckpt)["pscore"]
            log(f"  InceptionTime repeat {repeat} fold {fold}: from checkpoint")
            continue
        tr = np.flatnonzero(np.isin(win_part, tr_p))
        te = np.flatnonzero(np.isin(win_part, te_p))
        std = models.ChannelStandardizer().fit(X[tr])
        p = models.inception_ensemble_predict(std.transform(X[tr]), labels[win_part[tr]].astype(np.float32),
                                              win_part[tr], std.transform(X[te]), seed=cfg.SEED + 100 * repeat + fold)
        pscore = mean_by_participant(win_part[te], p[:, None], te_p)[:, 0]
        oof[te_p, repeat] = pscore
        np.savez(ckpt, te_p=te_p, pscore=pscore)
        log(f"  InceptionTime repeat {repeat} fold {fold}: fold AUC={auc(pscore, labels[te_p]):.3f}")
    return oof


# ============================================================
# Baselines (participant-level logistic regression, same splits)
# ============================================================
def _logit_pipeline():
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression())


def run_baseline(Z, labels, splits, perm):
    """Z [n_participants, n_features]. No hyperparameters, so there is no inner loop.
    Returns (oof [n, n_repeats] P(MS), null_aucs [n_perm])."""
    n_rep = max(s[0] for s in splits) + 1
    oof = np.full((len(labels), n_rep), np.nan)
    for repeat, _, tr, te in splits:
        oof[te, repeat] = _logit_pipeline().fit(Z[tr], labels[tr]).predict_proba(Z[te])[:, 1]
    null = []
    rep0 = [s for s in splits if s[0] == 0]
    for y_perm in perm:
        scores = np.full(len(labels), np.nan)
        for _, _, tr, te in rep0:
            if len(np.unique(y_perm[tr])) < 2:
                continue
            scores[te] = _logit_pipeline().fit(Z[tr], y_perm[tr]).predict_proba(Z[te])[:, 1]
        null.append(auc(scores, y_perm))
    return oof, np.array(null)


# ============================================================
# Statistics
# ============================================================
def bootstrap_auc_ci(scores, labels, n_boot=cfg.N_BOOTSTRAP, seed=cfg.SEED):
    """Percentile 95% CI, resampling participants within each group."""
    rng = np.random.default_rng(seed + 2)
    idx1, idx0 = np.flatnonzero(labels == 1), np.flatnonzero(labels == 0)
    boots = [auc(scores[np.r_[rng.choice(idx1, len(idx1)), rng.choice(idx0, len(idx0))]],
                 np.r_[np.ones(len(idx1)), np.zeros(len(idx0))]) for _ in range(n_boot)]
    return np.percentile(boots, [2.5, 97.5])


def permutation_p(observed, null):
    null = np.asarray(null)
    null = null[~np.isnan(null)]
    return (1 + np.sum(null >= observed)) / (1 + len(null)) if len(null) else np.nan


def delong_test(y, s1, s2):
    """Two-sided DeLong test for two correlated AUCs on the same participants
    (DeLong et al., 1988, Biometrics 44:837-45; fast form: Sun & Xu, 2014, IEEE SPL 21:1389-93)."""
    y = np.asarray(y).astype(bool)

    def components(s):
        pos, neg = s[y], s[~y]
        psi = (pos[:, None] > neg[None, :]) + 0.5 * (pos[:, None] == neg[None, :])
        return psi.mean(), psi.mean(axis=1), psi.mean(axis=0)

    a1, v10_1, v01_1 = components(np.asarray(s1, float))
    a2, v10_2, v01_2 = components(np.asarray(s2, float))
    s10 = np.cov(np.vstack([v10_1, v10_2]))
    s01 = np.cov(np.vstack([v01_1, v01_2]))
    var = (s10[0, 0] + s10[1, 1] - 2 * s10[0, 1]) / y.sum() + (s01[0, 0] + s01[1, 1] - 2 * s01[0, 1]) / (~y).sum()
    z = (a1 - a2) / np.sqrt(var) if var > 0 else np.nan
    return a1, a2, z, 2 * stats.norm.sf(abs(z)) if np.isfinite(z) else np.nan


def incremental_value(labels, sdmt, gaze_score):
    """Does the gaze model's out-of-fold score add to SDMT? Nested logistic models fitted
    on all participants with both values: LRT (chi2, df=1) and DeLong between the two
    models' fitted AUCs (in-sample; the LRT is the formal test)."""
    import statsmodels.api as sm
    ok = ~np.isnan(sdmt) & ~np.isnan(gaze_score)
    y = labels[ok].astype(float)
    z = lambda v: (v - v.mean()) / v.std()
    X0 = sm.add_constant(z(sdmt[ok]))
    X1 = sm.add_constant(np.column_stack([z(sdmt[ok]), z(gaze_score[ok])]))
    m0, m1 = sm.Logit(y, X0).fit(disp=0), sm.Logit(y, X1).fit(disp=0)
    lr = 2 * (m1.llf - m0.llf)
    a0, a1, dz, dp = delong_test(y, m0.predict(X0), m1.predict(X1))
    return {"n_participants": int(ok.sum()), "LR_chi2": lr, "LR_df": 1, "LR_p": stats.chi2.sf(lr, 1),
            "gaze_coef_z": m1.params[2], "gaze_coef_p": m1.pvalues[2],
            "AUC_SDMT": a0, "AUC_SDMT_plus_gaze": a1, "DeLong_z": dz, "DeLong_p": dp}
