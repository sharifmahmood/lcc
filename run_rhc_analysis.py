import os
import time
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.spatial import cKDTree
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
import statsmodels.api as sm

from lcc import run_lcc, compute_lcc_components
from crump_trimming import run_crump_trimming
from Bernhard_svm import run_one_class_svm_support
from li_overlap import run_overlap_weighting
from estimators import compute_balance_metrics, estimate_nn_matching_att, estimate_aipw_att

warnings.filterwarnings("ignore", category=RuntimeWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

BASE_DIR = "/Users/smahmood1/Desktop/LCC_Paper"
FIG_DIR = os.path.join(BASE_DIR, "fig")
RES_DIR = os.path.join(BASE_DIR, "python", "results")
os.makedirs(FIG_DIR, exist_ok=True)
os.makedirs(RES_DIR, exist_ok=True)

plt.rcParams.update({
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "legend.fontsize": 8.5,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "figure.dpi": 150,
    "savefig.dpi": 300,
})


def load_rhc_data():
    rhc = pd.read_csv(os.path.join(BASE_DIR, "rhc.csv"))
    vars_50 = [
        "age", "sex", "race", "edu", "income", "ninsclas", "cat1", "das2d3pc", "dnr1",
        "ca", "surv2md1", "aps1", "scoma1", "wtkilo1", "temp1", "meanbp1", "resp1",
        "hrt1", "pafi1", "paco21", "ph1", "wblc1", "hema1", "sod1", "pot1", "crea1",
        "bili1", "alb1", "resp", "card", "neuro", "gastr", "renal", "meta", "hema",
        "seps", "trauma", "ortho", "cardiohx", "chfhx", "dementhx", "psychhx",
        "chrpulhx", "renalhx", "liverhx", "gibledhx", "malighx", "immunhx",
        "transhx", "amihx",
    ]
    X_enc = pd.get_dummies(rhc[vars_50], drop_first=True, dtype=float)
    feature_cols = list(X_enc.columns)

    df = X_enc.copy()
    df["T"] = (rhc["swang1"] == "RHC").astype(int)
    df["Y_dth30"] = (rhc["dth30"] == "Yes").astype(float)
    df["Y_death"] = (rhc["death"] == "Yes").astype(float)

    X_std = StandardScaler().fit_transform(X_enc.values)
    lr = LogisticRegression(C=1e4, max_iter=3000, solver="lbfgs")
    lr.fit(X_std, df["T"])
    df["e_hat"] = lr.predict_proba(X_std)[:, 1]
    return df, X_std, feature_cols


def _nn_match_pairs_and_ci(df_sub, y_col, feature_cols, ps_col="e_hat", metric="propensity", n_boot=400, seed=42):
    """1:1 NN matching with replacement, returning RD, SE, 95% CI, OR, OR 95% CI, and balance."""
    T = df_sub["T"].values == 1
    Y = df_sub[y_col].values.astype(float)
    Y_tr = Y[T]
    Y_ctrl = Y[~T]

    if metric == "propensity":
        Z = df_sub[ps_col].values.reshape(-1, 1)
    elif metric == "mahalanobis":
        X_all = df_sub[feature_cols].values.astype(float)
        cov = np.cov(X_all, rowvar=False) + 1e-6 * np.eye(len(feature_cols))
        L = np.linalg.cholesky(np.linalg.inv(cov))
        Z = X_all @ L
    else:
        raise ValueError(metric)

    tree_ctrl = cKDTree(Z[~T])
    _, idx = tree_ctrl.query(Z[T], k=1)

    diffs = Y_tr - Y_ctrl[idx]
    rd = float(np.mean(diffs))

    # Matched-sample weights for balance and logistic OR
    ctrl_mult = np.bincount(idx, minlength=(~T).sum()).astype(float)
    weights = np.zeros(len(df_sub), dtype=float)
    weights[T] = 1.0
    weights[~T] = ctrl_mult
    bal = compute_balance_metrics(df_sub, feature_cols, weights=weights)

    # Pairs bootstrap for RD SE and CI
    rng = np.random.default_rng(seed)
    n_pairs = len(diffs)
    boot_rds = np.empty(n_boot)
    for b in range(n_boot):
        draw = rng.integers(0, n_pairs, size=n_pairs)
        boot_rds[b] = np.mean(diffs[draw])
    rd_se = float(np.std(boot_rds, ddof=1))
    rd_ci = (float(np.percentile(boot_rds, 2.5)), float(np.percentile(boot_rds, 97.5)))

    # Odds Ratio via weighted GLM (matched sample)
    Y_m = np.concatenate([Y_tr, Y_ctrl[idx]])
    T_m = np.concatenate([np.ones(n_pairs), np.zeros(n_pairs)])
    glm = sm.GLM(Y_m, sm.add_constant(T_m), family=sm.families.Binomial()).fit(cov_type="HC1")
    or_est = float(np.exp(glm.params[1]))
    ci_log = glm.conf_int()[1]
    or_ci = (float(np.exp(ci_log[0])), float(np.exp(ci_log[1])))

    return {
        "rd": rd,
        "rd_se": rd_se,
        "rd_ci_low": rd_ci[0],
        "rd_ci_high": rd_ci[1],
        "or": or_est,
        "or_ci_low": or_ci[0],
        "or_ci_high": or_ci[1],
        "max_smd": bal["max_abs_smd"],
        "mean_smd": bal["mean_abs_smd"],
        "n_imbalanced": bal["n_imbalanced"],
        "smds": bal["smds"],
    }


def _unadjusted_stats(df_sub, y_col, feature_cols, weights=None):
    T = df_sub["T"].values == 1
    Y = df_sub[y_col].values.astype(float)
    if weights is None:
        w1 = np.ones(T.sum()) / T.sum()
        w0 = np.ones((~T).sum()) / (~T).sum()
        glm = sm.GLM(Y, sm.add_constant(T.astype(float)), family=sm.families.Binomial()).fit(cov_type="HC1")
    else:
        w = np.asarray(weights, dtype=float)
        w1 = w[T] / np.sum(w[T])
        w0 = w[~T] / np.sum(w[~T])
        glm = sm.GLM(Y, sm.add_constant(T.astype(float)), family=sm.families.Binomial(), freq_weights=w).fit()

    p1 = float(np.sum(w1 * Y[T]))
    p0 = float(np.sum(w0 * Y[~T]))
    rd = p1 - p0

    rng = np.random.default_rng(42)
    n_tot = len(df_sub)
    boot = np.empty(400)
    w_arr = np.ones(n_tot) if weights is None else np.asarray(weights, dtype=float)
    for b in range(400):
        idx = rng.integers(0, n_tot, size=n_tot)
        tb = T[idx]
        yb = Y[idx]
        wb = w_arr[idx]
        m1 = np.sum(wb[tb] * yb[tb]) / np.sum(wb[tb])
        m0 = np.sum(wb[~tb] * yb[~tb]) / np.sum(wb[~tb])
        boot[b] = m1 - m0
    rd_se = float(np.std(boot, ddof=1))
    rd_ci = (float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5)))

    or_est = float(np.exp(glm.params[1]))
    ci_log = glm.conf_int()[1]
    or_ci = (float(np.exp(ci_log[0])), float(np.exp(ci_log[1])))
    bal = compute_balance_metrics(df_sub, feature_cols, weights=weights)
    return {
        "rd": rd,
        "rd_se": rd_se,
        "rd_ci_low": rd_ci[0],
        "rd_ci_high": rd_ci[1],
        "or": or_est,
        "or_ci_low": or_ci[0],
        "or_ci_high": or_ci[1],
        "max_smd": bal["max_abs_smd"],
        "mean_smd": bal["mean_abs_smd"],
        "n_imbalanced": bal["n_imbalanced"],
        "smds": bal["smds"],
    }


def _dr_stats(df_sub, y_col, feature_cols, ps_col="e_hat", n_boot=400, seed=42):
    rd = estimate_aipw_att(df_sub, y_col, feature_cols, ps_col=ps_col, well_outcome=False)
    rng = np.random.default_rng(seed)
    n_tot = len(df_sub)
    boot = []
    for _ in range(n_boot):
        idx = rng.integers(0, n_tot, size=n_tot)
        est = estimate_aipw_att(df_sub.iloc[idx], y_col, feature_cols, ps_col=ps_col, well_outcome=False)
        if not np.isnan(est):
            boot.append(est)
    boot = np.asarray(boot)
    return {
        "rd": rd,
        "rd_se": float(np.std(boot, ddof=1)),
        "rd_ci_low": float(np.percentile(boot, 2.5)),
        "rd_ci_high": float(np.percentile(boot, 97.5)),
    }


def run_rhc():
    print("=== Running SUPPORT / RHC Empirical Analysis ===")
    df, X_std, feature_cols = load_rhc_data()
    print(f"Loaded RHC: N={len(df)}, Treated={df['T'].sum()}, Control={(1-df['T']).sum()}, p={len(feature_cols)}")

    # 1. Caliper diagnostics for Mahalanobis LCC (matching original D^2=90 -> D=sqrt(90)~9.487)
    omega_grid = np.linspace(5.0, 15.0, 21)
    diag_rows = []
    for w in omega_grid:
        sub, _, info = run_lcc(df, X_std, omega=w, metric="mahalanobis", size_metric="satt", return_info=True)
        n_ret = len(sub)
        n1_ret = int(sub["T"].sum()) if n_ret > 0 else 0
        diag_rows.append({"omega": w, "n_ret": n_ret, "n_tr": n1_ret, "n_ctrl": n_ret - n1_ret, "n_comp": len(info["components"])})
    df_diag = pd.DataFrame(diag_rows)
    df_diag.to_csv(os.path.join(RES_DIR, "rhc_caliper_diag.csv"), index=False)

    # Chosen caliper: omega = 9.487 (D^2 = 90)
    omega_star = float(np.sqrt(90.0))
    t0 = time.perf_counter()
    df_lcc, mask_lcc, info_lcc = run_lcc(df, X_std, omega=omega_star, metric="mahalanobis", size_metric="satt", return_info=True)
    lcc_time = time.perf_counter() - t0
    print(f"LCC (Mahalanobis, omega={omega_star:.3f}): N={len(df_lcc)}, N1={df_lcc['T'].sum()}, N0={(1-df_lcc['T']).sum()}, time={lcc_time:.3f}s")
    print("Top 5 components:\n", info_lcc["components"].head(5).to_string(index=False))

    # Cross-tab of RHC vs 30-day death and overall death
    print("\n30-day death (dth30) Full vs LCC:")
    print(pd.crosstab(df["T"], df["Y_dth30"], margins=True))
    print(pd.crosstab(df_lcc["T"], df_lcc["Y_dth30"], margins=True))
    print("\nOverall death (death) Full vs LCC:")
    print(pd.crosstab(df["T"], df["Y_death"], margins=True))
    print(pd.crosstab(df_lcc["T"], df_lcc["Y_death"], margins=True))

    # Compare trimming methods on RHC
    df_crump, _ = run_crump_trimming(df, "e_hat", alpha=0.10)
    df_svm, _ = run_one_class_svm_support(df, X_std, nu=0.05)
    df_ow, _ = run_overlap_weighting(df, "e_hat")

    # Outcome & Balance Evaluation on Y_dth30 (30-day mortality) and Y_death
    rows = []
    for y_col, y_label in [("Y_dth30", "30-Day Mortality"), ("Y_death", "Overall Mortality")]:
        configs = [
            ("Full Sample", "Unadjusted", lambda: _unadjusted_stats(df, y_col, feature_cols), len(df), int(df["T"].sum())),
            ("Full Sample", "1:1 PS Matching", lambda: _nn_match_pairs_and_ci(df, y_col, feature_cols, metric="propensity"), len(df), int(df["T"].sum())),
            ("Full Sample", "1:1 Mahalanobis Matching", lambda: _nn_match_pairs_and_ci(df, y_col, feature_cols, metric="mahalanobis"), len(df), int(df["T"].sum())),
            ("LCC Common Support", "Unadjusted", lambda: _unadjusted_stats(df_lcc, y_col, feature_cols), len(df_lcc), int(df_lcc["T"].sum())),
            ("LCC Common Support", "1:1 PS Matching", lambda: _nn_match_pairs_and_ci(df_lcc, y_col, feature_cols, metric="propensity"), len(df_lcc), int(df_lcc["T"].sum())),
            ("LCC Common Support", "1:1 Mahalanobis Matching", lambda: _nn_match_pairs_and_ci(df_lcc, y_col, feature_cols, metric="mahalanobis"), len(df_lcc), int(df_lcc["T"].sum())),
            ("Crump [0.1, 0.9]", "1:1 PS Matching", lambda: _nn_match_pairs_and_ci(df_crump, y_col, feature_cols, metric="propensity"), len(df_crump), int(df_crump["T"].sum())),
            ("Crump [0.1, 0.9]", "1:1 Mahalanobis Matching", lambda: _nn_match_pairs_and_ci(df_crump, y_col, feature_cols, metric="mahalanobis"), len(df_crump), int(df_crump["T"].sum())),
            ("One-Class SVM", "1:1 Mahalanobis Matching", lambda: _nn_match_pairs_and_ci(df_svm, y_col, feature_cols, metric="mahalanobis"), len(df_svm), int(df_svm["T"].sum())),
            ("Overlap Weighting (ATO)", "Weighted", lambda: _unadjusted_stats(df_ow, y_col, feature_cols, weights=df_ow["ow_weight"].values), len(df_ow), int(df_ow["T"].sum())),
        ]
        for region, est_name, fn, n_tot, n_tr in configs:
            res = fn()
            rows.append({
                "outcome": y_label,
                "region": region,
                "estimator": est_name,
                "n_tot": n_tot,
                "n_tr": n_tr,
                "n_ctrl": n_tot - n_tr,
                "rd": res["rd"],
                "rd_se": res["rd_se"],
                "rd_ci_low": res["rd_ci_low"],
                "rd_ci_high": res["rd_ci_high"],
                "or": res["or"],
                "or_ci_low": res["or_ci_low"],
                "or_ci_high": res["or_ci_high"],
                "max_smd": res["max_smd"],
                "mean_smd": res["mean_smd"],
                "n_imbalanced": res["n_imbalanced"],
            })

        # Add Doubly Robust (AIPW) for Full, LCC, Crump
        for reg_name, sub_df in [("Full Sample", df), ("LCC Common Support", df_lcc), ("Crump [0.1, 0.9]", df_crump)]:
            dr = _dr_stats(sub_df, y_col, feature_cols)
            rows.append({
                "outcome": y_label,
                "region": reg_name,
                "estimator": "Doubly Robust (AIPW)",
                "n_tot": len(sub_df),
                "n_tr": int(sub_df["T"].sum()),
                "n_ctrl": int((1 - sub_df["T"]).sum()),
                "rd": dr["rd"],
                "rd_se": dr["rd_se"],
                "rd_ci_low": dr["rd_ci_low"],
                "rd_ci_high": dr["rd_ci_high"],
                "or": np.nan,
                "or_ci_low": np.nan,
                "or_ci_high": np.nan,
                "max_smd": np.nan,
                "mean_smd": np.nan,
                "n_imbalanced": np.nan,
            })

    df_res = pd.DataFrame(rows)
    df_res.to_csv(os.path.join(RES_DIR, "rhc_results.csv"), index=False)
    print("\nRHC Results (30-Day Mortality):")
    print(df_res[df_res["outcome"] == "30-Day Mortality"].drop(columns=["outcome"]).round(4).to_string(index=False))

    # Figure A: RHC Diagnostics (Caliper Curve + Scree Plot)
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.1))
    axes[0].plot(df_diag["omega"], df_diag["n_tr"], "o-", color="#1f77b4", linewidth=1.8, markersize=4.5)
    axes[0].axvline(omega_star, color="#d62728", linestyle="--", linewidth=1.3, label=f"Selected $\\omega = {omega_star:.2f}$ ($D^2=90$)")
    axes[0].set_xlabel("Mahalanobis Threshold $\\omega$")
    axes[0].set_ylabel("LCC Treated Units ($|V_{(1)} \\cap V_1|$)")
    axes[0].set_title("SUPPORT Data: Caliper Sensitivity Curve")
    axes[0].grid(alpha=0.25, linestyle="--")
    axes[0].legend(frameon=True, fontsize=8.5)

    comp_top = info_lcc["components"].head(10)
    axes[1].plot(np.arange(1, len(comp_top) + 1), comp_top["n_treated"], "o-", color="#2ca02c", linewidth=1.8, markersize=5)
    axes[1].set_xlabel("Connected Component Rank")
    axes[1].set_ylabel("Treated Units in Component")
    axes[1].set_title(f"Component Size Scree Plot ($\\omega = {omega_star:.2f}$)")
    axes[1].set_xticks(np.arange(1, max(2, len(comp_top) + 1)))
    axes[1].grid(alpha=0.25, linestyle="--")
    plt.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "rhc_diagnostics.pdf"), bbox_inches="tight")
    fig.savefig(os.path.join(FIG_DIR, "rhc_diagnostics.png"), bbox_inches="tight")
    plt.close(fig)

    # Figure B: Propensity Score Mirror Histogram (Full vs LCC)
    fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.2), sharey=True)
    bins = np.linspace(0, 1, 26)
    for ax, sub, title in [
        (axes[0], df, f"Original SUPPORT Sample ($N={len(df)}$)"),
        (axes[1], df_lcc, f"Under LCC Common Support ($N={len(df_lcc)}$)"),
    ]:
        ps_tr = sub.loc[sub["T"] == 1, "e_hat"].values
        ps_ctrl = sub.loc[sub["T"] == 0, "e_hat"].values
        h_tr, edges = np.histogram(ps_tr, bins=bins, density=True)
        h_ctrl, _ = np.histogram(ps_ctrl, bins=bins, density=True)
        centers = 0.5 * (edges[:-1] + edges[1:])
        width = edges[1] - edges[0]
        ax.bar(centers, h_tr, width=width * 0.9, color="#d62728", alpha=0.75, label="RHC (Treated)")
        ax.bar(centers, -h_ctrl, width=width * 0.9, color="#1f77b4", alpha=0.75, label="No RHC (Control)")
        ax.axhline(0, color="black", linewidth=0.8)
        ax.axvline(0.1, color="gray", linestyle=":", linewidth=1.0)
        ax.axvline(0.9, color="gray", linestyle=":", linewidth=1.0)
        ax.set_xlabel("Estimated Propensity Score $\\hat{e}(\\mathbf{x})$")
        ax.set_title(title)
        ax.grid(alpha=0.2, linestyle="--")
    axes[0].set_ylabel("Density (Controls Plotted Downward)")
    axes[0].legend(loc="upper right", frameon=True, fontsize=8.5)
    plt.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "rhc_ps_overlap.pdf"), bbox_inches="tight")
    fig.savefig(os.path.join(FIG_DIR, "rhc_ps_overlap.png"), bbox_inches="tight")
    plt.close(fig)

    # Figure C: Love Plot of |SMD| across top 25 most imbalanced covariates
    smd_unm = compute_balance_metrics(df, feature_cols)["smds"]
    smd_ps_full = _nn_match_pairs_and_ci(df, "Y_dth30", feature_cols, metric="propensity", n_boot=10)["smds"]
    smd_ps_lcc = _nn_match_pairs_and_ci(df_lcc, "Y_dth30", feature_cols, metric="propensity", n_boot=10)["smds"]
    smd_maha_lcc = _nn_match_pairs_and_ci(df_lcc, "Y_dth30", feature_cols, metric="mahalanobis", n_boot=10)["smds"]

    top_vars = sorted(smd_unm.keys(), key=lambda k: smd_unm[k], reverse=True)[:25][::-1]
    y_idx = np.arange(len(top_vars))
    fig, ax = plt.subplots(figsize=(7.6, 6.8))
    ax.plot([smd_unm[v] for v in top_vars], y_idx, "o-", color="#7f7f7f", label="Unmatched (Full)", markersize=4.5, alpha=0.85)
    ax.plot([smd_ps_full[v] for v in top_vars], y_idx, "s--", color="#ff7f0e", label="1:1 PS Match (No LCC)", markersize=4.5)
    ax.plot([smd_ps_lcc[v] for v in top_vars], y_idx, "^-", color="#1f77b4", label="1:1 PS Match (With LCC)", markersize=5)
    ax.plot([smd_maha_lcc[v] for v in top_vars], y_idx, "D-", color="#2ca02c", label="1:1 Mahalanobis Match (With LCC)", markersize=4.5)
    ax.axvline(0.1, color="black", linestyle="--", linewidth=1.1, label="Balance Threshold (0.10)")
    ax.set_yticks(y_idx)
    ax.set_yticklabels(top_vars, fontsize=8)
    ax.set_xlabel("Absolute Standardized Mean Difference ($|\\mathrm{SMD}|$)")
    ax.set_title("Covariate Balance (Love Plot) on SUPPORT RHC Dataset (Top 25 Covariates)")
    ax.grid(alpha=0.25, linestyle="--")
    ax.legend(loc="lower right", frameon=True, fontsize=8.5)
    plt.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "rhc_loveplot.pdf"), bbox_inches="tight")
    fig.savefig(os.path.join(FIG_DIR, "rhc_loveplot.png"), bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    run_rhc()
    print("\nRHC empirical analysis completed successfully.")
