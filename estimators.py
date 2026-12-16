import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from sklearn.linear_model import LinearRegression, LogisticRegression


def compute_balance_metrics(df_sub, feature_cols, weights=None):
    """
    Compute absolute Standardized Mean Differences (|SMD|) across covariates.
    Uses pooled standard deviation denominator: sqrt((s1^2 + s0^2) / 2).
    """
    tr = df_sub["T"].values == 1
    ctrl = df_sub["T"].values == 0
    if tr.sum() < 2 or ctrl.sum() < 2:
        return {"max_abs_smd": np.nan, "mean_abs_smd": np.nan, "n_imbalanced": np.nan, "smds": {}}

    X = df_sub[feature_cols].values.astype(float)
    X1 = X[tr]
    X0 = X[ctrl]

    if weights is not None:
        w1 = np.asarray(weights[tr], dtype=float)
        w0 = np.asarray(weights[ctrl], dtype=float)
        w1 = w1 / np.sum(w1) if np.sum(w1) > 0 else np.ones_like(w1) / len(w1)
        w0 = w0 / np.sum(w0) if np.sum(w0) > 0 else np.ones_like(w0) / len(w0)
        m1 = np.sum(w1[:, None] * X1, axis=0)
        m0 = np.sum(w0[:, None] * X0, axis=0)
        v1 = np.sum(w1[:, None] * (X1 - m1) ** 2, axis=0)
        v0 = np.sum(w0[:, None] * (X0 - m0) ** 2, axis=0)
    else:
        m1 = np.mean(X1, axis=0)
        m0 = np.mean(X0, axis=0)
        v1 = np.var(X1, axis=0, ddof=1)
        v0 = np.var(X0, axis=0, ddof=1)

    denom = np.sqrt(0.5 * (v1 + v0))
    smd = np.where(denom > 1e-12, np.abs(m1 - m0) / denom, 0.0)
    return {
        "max_abs_smd": float(np.max(smd)),
        "mean_abs_smd": float(np.mean(smd)),
        "n_imbalanced": int(np.sum(smd > 0.1)),
        "smds": dict(zip(feature_cols, smd)),
    }


def _design_matrix_correct(df_sub, feature_cols):
    X = df_sub[feature_cols].values.astype(float)
    if X.shape[1] >= 3:
        x1, x2, x3 = X[:, 0], X[:, 1], X[:, 2]
        r2 = x1**2 + x2**2 + x3**2
        cols = [1.0 / (r2 + 0.5), x1 * x2, x1, x2, x3, x1**2, x2**2, x3**2]
        if X.shape[1] > 3:
            cols.extend([X[:, j] for j in range(3, X.shape[1])])
        return np.column_stack(cols)
    else:
        x1, x2 = X[:, 0], X[:, 1]
        return np.column_stack([np.sin(x1), x2**2, x2, x1, x1**2])


def estimate_ols_att(df_sub, y_col, feature_cols, well_specified=True):
    """
    Estimate ATT via OLS outcome regression with treatment-covariate interactions
    centered at the treated-unit sample mean (Lin 2013 / Imbens-Wooldridge).
    """
    T = df_sub["T"].values.astype(float)
    Y = df_sub[y_col].values.astype(float)
    if (T == 1).sum() < 5 or (T == 0).sum() < 5:
        return np.nan

    Z = _design_matrix_correct(df_sub, feature_cols) if well_specified else df_sub[feature_cols].values.astype(float)
    Z_tr_mean = np.mean(Z[T == 1], axis=0)
    Z_c = Z - Z_tr_mean

    design = np.column_stack([T, Z_c, T[:, None] * Z_c])
    reg = LinearRegression().fit(design, Y)
    return float(reg.coef_[0])


def estimate_nn_matching_att(df_sub, y_col, feature_cols=None, ps_col=None, metric="mahalanobis"):
    """
    1:1 Nearest-Neighbor Matching with replacement for ATT.
    Returns (att_estimate, matched_balance_metrics).
    """
    T = df_sub["T"].values == 1
    if T.sum() < 2 or (~T).sum() < 2:
        return np.nan, {"max_abs_smd": np.nan, "mean_abs_smd": np.nan}

    Y = df_sub[y_col].values.astype(float)
    Y_tr = Y[T]
    Y_ctrl = Y[~T]

    if metric == "propensity":
        if ps_col is None:
            raise ValueError("ps_col required for propensity matching")
        Z = df_sub[ps_col].values.reshape(-1, 1)
    elif metric == "euclidean":
        Z = df_sub[feature_cols].values.astype(float)
        stds = np.std(Z, axis=0)
        stds = np.where(stds < 1e-12, 1.0, stds)
        Z = Z / stds
    elif metric == "mahalanobis":
        X_all = df_sub[feature_cols].values.astype(float)
        cov = np.cov(X_all, rowvar=False)
        if cov.ndim == 0:
            cov = np.array([[float(cov)]])
        cov_reg = cov + 1e-8 * np.eye(cov.shape[0])
        L = np.linalg.cholesky(np.linalg.inv(cov_reg))
        Z = X_all @ L
    else:
        raise ValueError(f"Unknown NN matching metric: {metric}")

    tree_ctrl = cKDTree(Z[~T])
    _, idx = tree_ctrl.query(Z[T], k=1)
    att = float(np.mean(Y_tr - Y_ctrl[idx]))

    # Compute post-matching covariate balance using matching multiplicity weights
    bal = {"max_abs_smd": np.nan, "mean_abs_smd": np.nan}
    if feature_cols is not None:
        ctrl_counts = np.bincount(idx, minlength=(~T).sum()).astype(float)
        weights = np.zeros(len(df_sub), dtype=float)
        weights[T] = 1.0
        weights[~T] = ctrl_counts
        bal = compute_balance_metrics(df_sub, feature_cols, weights=weights)

    return att, bal


def estimate_aipw_att(df_sub, y_col, feature_cols, ps_col="e_hat_well", well_outcome=True):
    """
    Doubly Robust / Augmented IPW estimator for ATT on the retained subsample.
    Fits control outcome model mu0(x) on controls in df_sub, and uses Hajek-normalized
    odds weights e(x) / (1 - e(x)) clipped at 0.99 for numerical stability.
    """
    T = df_sub["T"].values == 1
    if T.sum() < 5 or (~T).sum() < 5:
        return np.nan

    Y = df_sub[y_col].values.astype(float)
    Z = _design_matrix_correct(df_sub, feature_cols) if well_outcome else df_sub[feature_cols].values.astype(float)

    reg0 = LinearRegression().fit(Z[~T], Y[~T])
    mu0_hat = reg0.predict(Z)

    e_hat = np.clip(df_sub[ps_col].values.astype(float), 1e-4, 0.99)
    odds = e_hat[~T] / (1.0 - e_hat[~T])
    w_ctrl = odds / np.sum(odds) if np.sum(odds) > 0 else np.ones_like(odds) / len(odds)

    term_tr = np.mean(Y[T] - mu0_hat[T])
    term_ctrl = np.sum(w_ctrl * (Y[~T] - mu0_hat[~T]))
    return float(term_tr - term_ctrl)


def estimate_overlap_weighting_ato(df_sub, y_col):
    """Weighted difference-in-means for Overlap Weighting (ATO)."""
    if "ow_weight" not in df_sub.columns:
        raise ValueError("ow_weight column missing")
    T = df_sub["T"].values == 1
    w = df_sub["ow_weight"].values.astype(float)
    Y = df_sub[y_col].values.astype(float)
    w1 = w[T] / np.sum(w[T])
    w0 = w[~T] / np.sum(w[~T])
    return float(np.sum(w1 * Y[T]) - np.sum(w0 * Y[~T]))
