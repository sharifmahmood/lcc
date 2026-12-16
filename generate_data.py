import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression


# -----------------------------------------------------------------------------
# Scenario A: Non-Convex (Hole / Annulus) Common Support DGP
# -----------------------------------------------------------------------------
def generate_simulation_data(n=10000, seed=42):
    """
    Generate 3D multivariate Gaussian covariates N(0, 2I) with non-convex
    propensity e(x) = clip((4 - (x1^2 + x2^2 + x3^2)) / 3.5, 0, 1).
    Treated units concentrate near the origin (creating a central lack-of-overlap hole)
    while controls occupy the perimeter; overlap holds on the intermediate spherical shell.
    """
    rng = np.random.default_rng(seed)

    X = rng.normal(loc=0.0, scale=np.sqrt(2.0), size=(n, 3))
    x1, x2, x3 = X[:, 0], X[:, 1], X[:, 2]

    r2 = x1**2 + x2**2 + x3**2
    e_x = np.clip((4.0 - r2) / 3.5, 0.0, 1.0)
    T = rng.binomial(1, e_x)

    denom = r2 + 0.5  # smooth bounded baseline near origin while retaining strong curvature
    noise = rng.normal(0.0, 1.0, size=n)

    # Homogeneous model: tau_i = 2
    Y0_homo = (3.0 / denom) + 0.5 * x1 * x2 + noise
    Y1_homo = Y0_homo + 2.0
    Y_homo = np.where(T == 1, Y1_homo, Y0_homo)

    # Heterogeneous model: tau_i = 2 + 2*x1 + 3*x2
    tau_hetero = 2.0 + 2.0 * x1 + 3.0 * x2
    Y0_hetero = Y0_homo
    Y1_hetero = Y0_hetero + tau_hetero
    Y_hetero = np.where(T == 1, Y1_hetero, Y0_hetero)

    df = pd.DataFrame(
        {
            "x1": x1,
            "x2": x2,
            "x3": x3,
            "T": T,
            "e_x": e_x,
            "Y_homo": Y_homo,
            "Y_hetero": Y_hetero,
            "tau_true_homo": np.full(n, 2.0),
            "tau_true_hetero": tau_hetero,
        }
    )
    return df, X


# -----------------------------------------------------------------------------
# Scenario B: Clustered / Multimodal Common Support DGP
# -----------------------------------------------------------------------------
def generate_clustered_data(n=2000, seed=42):
    """
    Generate clustered observational data in 2D:
      - Cluster 1 (40%): centered at (-3.0, 0.0), balanced overlap (e ~ 0.5)
      - Cluster 2 (40%): centered at (+3.0, 0.0), balanced overlap (e ~ 0.5)
      - Cluster 3 (18%): centered at (0.0, 0.2), control-only pocket inside the
        convex hull of Clusters 1 & 2 (e = 0)
      - Outliers (2%): isolated treated-only units near (0.0, 2.8) with no close controls.
    """
    rng = np.random.default_rng(seed)

    n1 = int(0.40 * n)
    n2 = int(0.40 * n)
    n_out = max(5, int(0.02 * n))
    n3 = n - n1 - n2 - n_out

    X1 = rng.normal(loc=[-3.0, 0.0], scale=0.55, size=(n1, 2))
    X2 = rng.normal(loc=[3.0, 0.0], scale=0.55, size=(n2, 2))
    X3 = rng.normal(loc=[0.0, 0.2], scale=0.45, size=(n3, 2))
    X_out = rng.normal(loc=[0.0, 2.8], scale=0.25, size=(n_out, 2))

    X = np.vstack([X1, X2, X3, X_out])
    cluster_id = np.concatenate(
        [np.zeros(n1, dtype=int), np.ones(n2, dtype=int), np.full(n3, 2), np.full(n_out, 3)]
    )

    e_x = np.concatenate(
        [
            np.clip(0.5 + 0.1 * (X1[:, 0] + 3.0), 0.2, 0.8),
            np.clip(0.5 - 0.1 * (X2[:, 0] - 3.0), 0.2, 0.8),
            np.zeros(n3),
            np.ones(n_out),
        ]
    )
    T = rng.binomial(1, e_x)

    x1, x2 = X[:, 0], X[:, 1]
    noise = rng.normal(0.0, 0.75, size=n)
    # Nonlinear baseline strongly dependent on position so bridging across empty space biases OLS/matching
    mu0 = 2.0 * np.cos(x1) + 0.9 * x2**2 - 1.5 * x2
    tau_hetero = 2.0 + 0.6 * x1 + 0.4 * x2
    Y0 = mu0 + noise
    Y1 = Y0 + tau_hetero
    Y = np.where(T == 1, Y1, Y0)

    df = pd.DataFrame(
        {
            "x1": x1,
            "x2": x2,
            "T": T,
            "e_x": e_x,
            "cluster": cluster_id,
            "Y_hetero": Y,
            "tau_true_hetero": tau_hetero,
        }
    )
    return df, X


# -----------------------------------------------------------------------------
# Scenario C: Varying Dimension p (Curse of Dimensionality Benchmark)
# -----------------------------------------------------------------------------
def generate_highdim_data(n=2000, p=10, seed=42):
    """
    Generate p-dimensional correlated Gaussian covariates where the first 3
    covariates drive non-convex treatment assignment and outcomes, and the
    remaining p - 3 covariates are moderately correlated nuisance variables.
    """
    rng = np.random.default_rng(seed)
    X = rng.normal(0.0, np.sqrt(2.0), size=(n, p))
    if p > 3:
        for j in range(3, p):
            X[:, j] = 0.4 * X[:, j % 3] + np.sqrt(1.0 - 0.4**2) * X[:, j]

    x1, x2, x3 = X[:, 0], X[:, 1], X[:, 2]
    r2 = x1**2 + x2**2 + x3**2
    e_x = np.clip((4.0 - r2) / 3.5, 0.0, 1.0)
    T = rng.binomial(1, e_x)

    noise = rng.normal(0.0, 1.0, size=n)
    tau_hetero = 2.0 + 2.0 * x1 + 3.0 * x2
    Y0 = (3.0 / (r2 + 0.5)) + 0.5 * x1 * x2 + noise
    Y1 = Y0 + tau_hetero
    Y_hetero = np.where(T == 1, Y1, Y0)

    data = {f"x{j+1}": X[:, j] for j in range(p)}
    data.update({"T": T, "e_x": e_x, "Y_hetero": Y_hetero, "tau_true_hetero": tau_hetero})
    df = pd.DataFrame(data)
    return df, X


def fit_propensity_scores(df, feature_cols=None):
    if feature_cols is None:
        feature_cols = [c for c in df.columns if c.startswith("x")]
    X_raw = df[feature_cols].values

    # Badly estimated (misspecified linear) model: Logit(e) = b0 + sum b_k x_k
    lr_bad = LogisticRegression(C=1e6, solver="lbfgs", max_iter=1000)
    lr_bad.fit(X_raw, df["T"])
    df["e_hat_bad"] = lr_bad.predict_proba(X_raw)[:, 1]

    # Well estimated (quadratic) model: includes squared terms + cross-interactions
    if len(feature_cols) >= 3:
        x1, x2, x3 = df[feature_cols[0]].values, df[feature_cols[1]].values, df[feature_cols[2]].values
        X_well = np.column_stack([(x1 + x2 + x3) ** 2, x1**2, x2**2, x3**2, x1, x2, x3])
        if len(feature_cols) > 3:
            X_well = np.hstack([X_well, df[feature_cols[3:]].values])
    else:
        X_well = np.hstack([X_raw, X_raw**2])
    lr_well = LogisticRegression(C=1e6, solver="lbfgs", max_iter=1000)
    lr_well.fit(X_well, df["T"])
    df["e_hat_well"] = lr_well.predict_proba(X_well)[:, 1]

    return df
