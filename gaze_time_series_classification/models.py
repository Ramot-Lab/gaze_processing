"""
Models: MiniRocket + ridge classifier (primary; Dempster, Schmidt & Webb, 2021, KDD) and
InceptionTime (deep comparison; Ismail Fawaz et al., 2020, Data Min Knowl Disc 34:1936-62),
both from aeon. Nothing here is a new architecture.

Ridge head. MiniRocket's standard classifier is scikit-learn's RidgeClassifierCV:
ridge regression on +-1 targets over an alpha grid. RidgeClassifierCV refits for every
alpha and inner fold, which at ~28k windows x 10k features makes the grouped inner CV
(~11 h) and a 1,000-permutation null (weeks) infeasible. WeightedRidge fits the SAME
objective - min sum_i w_i (y_i - x_i b - c)^2 + alpha |b|^2, intercept unpenalized, as
sklearn RidgeClassifier(fit_intercept=True) with sample_weight - in closed form from
weighted sufficient statistics, so each alpha costs one Cholesky solve and any number of
label vectors (true + permuted) share it. check_ridge_matches_sklearn verifies the match.
"""
import numpy as np
from scipy.linalg import cho_factor, cho_solve

from gaze_time_series_classification import config as cfg


# ============================================================
# Input standardization (training-fold statistics only)
# ============================================================
class ChannelStandardizer:
    """z-scores the two velocity channels with the training windows' mean/SD (pooled over
    all training windows and time points - never within a participant); the missing
    channel stays 0/1."""
    def fit(self, X):
        self.mean_ = X[:, :2, :].mean(axis=(0, 2))
        self.std_ = X[:, :2, :].std(axis=(0, 2)) + 1e-12
        return self

    def transform(self, X):
        out = X.copy()
        out[:, :2, :] = (out[:, :2, :] - self.mean_[None, :, None]) / self.std_[None, :, None]
        return out


# ============================================================
# MiniRocket features
# ============================================================
def minirocket_features(X_train, X_test, seed):
    """aeon MiniRocket fitted on the training windows only (its fit is label-free), then
    scaled as in aeon's MiniRocketClassifier (StandardScaler without centering)."""
    from aeon.transformations.collection.convolution_based import MiniRocket
    from sklearn.preprocessing import StandardScaler
    mr = MiniRocket(n_kernels=cfg.MINIROCKET_N_KERNELS, random_state=seed, n_jobs=-1)
    F_train = mr.fit_transform(X_train).astype(np.float32)
    F_test = mr.transform(X_test).astype(np.float32)
    scaler = StandardScaler(with_mean=False).fit(F_train)
    F_train = scaler.transform(F_train).astype(np.float32)
    F_test = scaler.transform(F_test).astype(np.float32)
    # Shift both by the training mean. The ridge intercept is unpenalized, so the fitted model
    # and its decisions are unchanged by a constant shift; it only keeps the float32 Gram
    # sums (RidgeStats) accurate - uncentered, the feature means swamp the variances.
    center = F_train.mean(axis=0, dtype=np.float64).astype(np.float32)
    F_train -= center
    F_test -= center
    return F_train, F_test


# ============================================================
# Weighted ridge (RidgeClassifier objective) from sufficient statistics
# ============================================================
class RidgeStats:
    """Weighted sums over a set of windows: S = sum w x x', sx = sum w x, sw = sum w,
    and, per label column, sy = sum w y, sxy = sum w x y (y in {-1, +1}). Stats of disjoint
    window sets add, so an inner fold's training stats = the sum of the other blocks.
    S (p x p) is kept in float32 - it is computed by a float32 product anyway - so three
    blocks fit in memory at 10k features (8 GB machine)."""
    def __init__(self, F, w, Y):
        Fw = F * w[:, None].astype(F.dtype)
        self.S = (Fw.T @ F).astype(np.float32, copy=False)
        self.sx = Fw.sum(axis=0, dtype=np.float64)
        self.sw = float(w.sum())
        self.sy = (w[:, None] * Y).sum(axis=0).astype(np.float64)
        self.sxy = (Fw.T @ Y).astype(np.float64)
        del Fw

    def solve(self, alpha, buf=None):
        return ridge_solve([self], alpha, buf)


def ridge_solve(stats, alpha, buf=None):
    """(coef [p, k], intercept [k]) for every label column at one alpha, fitted on the
    union of the window sets in `stats`. The centered Gram matrix is built and factorized
    in one float64 buffer (reused across calls when `buf` is given) - no p x p temporaries."""
    p = stats[0].S.shape[0]
    if buf is None:
        buf = np.empty((p, p), dtype=np.float64)
    sw = sum(s.sw for s in stats)
    xbar = sum(s.sx for s in stats) / sw
    ybar = sum(s.sy for s in stats) / sw
    sxy = sum(s.sxy for s in stats)
    np.copyto(buf, stats[0].S)
    for s in stats[1:]:
        buf += s.S
    for i0 in range(0, p, 1000):  # A -= sw * xbar xbar', in row chunks
        buf[i0:i0 + 1000] -= sw * np.outer(xbar[i0:i0 + 1000], xbar)
    buf[np.diag_indices(p)] += alpha
    rhs = sxy - sw * np.outer(xbar, ybar)
    coef = cho_solve(cho_factor(buf, lower=True, overwrite_a=True, check_finite=False), rhs,
                     check_finite=False)
    return coef, ybar - xbar @ coef


def signed_labels(y01):
    return np.where(np.asarray(y01) == 1, 1.0, -1.0)


def check_ridge_matches_sklearn(F, w, y01, alpha=1.0):
    """Max |difference| between WeightedRidge and sklearn RidgeClassifier decisions."""
    from sklearn.linear_model import RidgeClassifier
    ref = RidgeClassifier(alpha=alpha).fit(F.astype(np.float64), y01, sample_weight=w).decision_function(F)
    coef, b = RidgeStats(F.astype(np.float64), w, signed_labels(y01)[:, None]).solve(alpha)
    ours = (F.astype(np.float64) @ coef + b)[:, 0]
    return float(np.max(np.abs(ours - ref))), float(np.max(np.abs(ref)))


# ============================================================
# InceptionTime
# ============================================================
def inception_ensemble_predict(X_train, y_train, groups_train, X_test, seed):
    """Window-level P(MS) for X_test from an ensemble of cfg.INCEPTION_N_ENSEMBLE aeon
    InceptionTime networks (default architecture). Each member trains on the same number
    of windows per participant (equal participant weight) and stops early on the loss of
    a validation split of held-out PARTICIPANTS (20%), restoring the best weights."""
    import tensorflow as tf
    from aeon.networks import InceptionNetwork

    rng = np.random.default_rng(seed)
    probs = []
    for member in range(cfg.INCEPTION_N_ENSEMBLE):
        tf.keras.utils.set_random_seed(int(seed + member))
        participants = np.unique(groups_train)
        val_p = rng.choice(participants, size=max(1, int(0.2 * len(participants))), replace=False)
        idx_tr, idx_va = _balanced_indices(groups_train, rng, exclude=val_p), \
            _balanced_indices(groups_train, rng, only=val_p)

        # aeon expects (n_timepoints, n_channels) inside keras
        to_keras = lambda a: np.transpose(a, (0, 2, 1))
        input_layer, output_layer = InceptionNetwork().build_network(to_keras(X_train[:1]).shape[1:])
        output = tf.keras.layers.Dense(1, activation="sigmoid")(output_layer)
        model = tf.keras.models.Model(inputs=input_layer, outputs=output)
        model.compile(optimizer=tf.keras.optimizers.Adam(), loss="binary_crossentropy")
        model.fit(to_keras(X_train[idx_tr]), y_train[idx_tr], validation_data=(to_keras(X_train[idx_va]), y_train[idx_va]),
                  epochs=cfg.INCEPTION_MAX_EPOCHS, batch_size=cfg.INCEPTION_BATCH_SIZE, verbose=0,
                  callbacks=[tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=cfg.INCEPTION_PATIENCE,
                                                              restore_best_weights=True)])
        probs.append(model.predict(to_keras(X_test), batch_size=256, verbose=0)[:, 0])
        tf.keras.backend.clear_session()
    return np.mean(probs, axis=0)


def _balanced_indices(groups, rng, exclude=None, only=None):
    out = []
    for p in np.unique(groups):
        if (exclude is not None and p in exclude) or (only is not None and p not in only):
            continue
        idx = np.flatnonzero(groups == p)
        k = min(len(idx), cfg.INCEPTION_WINDOWS_PER_PARTICIPANT)
        out.append(rng.choice(idx, size=k, replace=False))
    return np.concatenate(out)
