import os
import time
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from generate_data import (
    generate_simulation_data,
    generate_clustered_data,
    generate_highdim_data,
    fit_propensity_scores,
)
from lcc import run_lcc, compute_lcc_components
from crump_trimming import run_crump_trimming
from king_convex import run_convex_hull
from fogarty_maxbox import run_maximum_box
from blackwell_cem import run_cem
from Bernhard_svm import run_one_class_svm_support
from li_overlap import run_overlap_weighting
from estimators import (
    compute_balance_metrics,
    estimate_ols_att,
    estimate_nn_matching_att,
    estimate_aipw_att,
    estimate_overlap_weighting_ato,
)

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
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "figure.dpi": 150,
    "savefig.dpi": 300,
})


def _evaluate_subset(df_sub, feature_cols, y_col, true_col, is_ow=False):
    """Evaluate all outcome estimators and balance on a retained subset."""
    n_ret = len(df_sub)
    n_tr = int(df_sub["T"].sum())
    n_ctrl = n_ret - n_tr

    if is_ow:
        w_tr = df_sub.loc[df_sub["T"] == 1, "ow_weight"].values
        true_csatt = float(np.average(df_sub.loc[df_sub["T"] == 1, true_col].values, weights=w_tr))
        ato = estimate_overlap_weighting_ato(df_sub, y_col)
        bal = compute_balance_metrics(df_sub, feature_cols, weights=df_sub["ow_weight"].values)
        return {
            "n_ret": n_ret,
            "n_tr": n_tr,
            "n_ctrl": n_ctrl,
            "true_csatt": true_csatt,
            "ols_mis": ato,
            "ols_cor": ato,
            "nn_maha": ato,
            "nn_ps_well": ato,
            "dr_mis": ato,
            "max_smd": bal["max_abs_smd"],
            "mean_smd": bal["mean_abs_smd"],
        }

    if n_tr < 5 or n_ctrl < 5:
        return {
            "n_ret": n_ret,
            "n_tr": n_tr,
            "n_ctrl": n_ctrl,
            "true_csatt": np.nan,
            "ols_mis": np.nan,
            "ols_cor": np.nan,
            "nn_maha": np.nan,
            "nn_ps_well": np.nan,
            "dr_mis": np.nan,
            "max_smd": np.nan,
            "mean_smd": np.nan,
        }

    true_csatt = float(df_sub.loc[df_sub["T"] == 1, true_col].mean())
    ols_mis = estimate_ols_att(df_sub, y_col, feature_cols, well_specified=False)
    ols_cor = estimate_ols_att(df_sub, y_col, feature_cols, well_specified=True)
    nn_maha, bal_maha = estimate_nn_matching_att(df_sub, y_col, feature_cols, metric="mahalanobis")
    nn_ps_well, _ = estimate_nn_matching_att(
        df_sub, y_col, feature_cols, ps_col="e_hat_well", metric="propensity"
    )
    dr_mis = estimate_aipw_att(df_sub, y_col, feature_cols, ps_col="e_hat_well", well_outcome=False)

    return {
        "n_ret": n_ret,
        "n_tr": n_tr,
        "n_ctrl": n_ctrl,
        "true_csatt": true_csatt,
        "ols_mis": ols_mis,
        "ols_cor": ols_cor,
        "nn_maha": nn_maha,
        "nn_ps_well": nn_ps_well,
        "dr_mis": dr_mis,
        "max_smd": bal_maha["max_abs_smd"],
        "mean_smd": bal_maha["mean_abs_smd"],
    }


def _aggregate_mc(records, method_order):
    df_rec = pd.DataFrame(records)
    rows = []
    for (n_val, outcome, method), grp in df_rec.groupby(["n", "outcome", "method"], sort=False):
        satt_full = grp["true_satt_full"].mean()
        csatt = grp["true_csatt"].mean()
        row = {
            "n": n_val,
            "outcome": outcome,
            "method": method,
            "n_ret": grp["n_ret"].mean(),
            "n_tr": grp["n_tr"].mean(),
            "n_ctrl": grp["n_ctrl"].mean(),
            "runtime_ms": grp["runtime_s"].mean() * 1000.0,
            "true_satt_full": satt_full,
            "true_csatt": csatt,
            "estimand_shift": csatt - satt_full,
            "max_smd": grp["max_smd"].mean(),
            "mean_smd": grp["mean_smd"].mean(),
        }
        for est in ["ols_mis", "ols_cor", "nn_maha", "nn_ps_well", "dr_mis"]:
            vals = grp[est].dropna()
            targets = grp.loc[vals.index, "true_csatt"]
            err = vals - targets
            row[f"{est}_mean"] = vals.mean()
            row[f"{est}_bias"] = err.mean()
            row[f"{est}_sd"] = vals.std(ddof=1)
            row[f"{est}_rmse"] = np.sqrt(np.mean(err**2))
        rows.append(row)
    out = pd.DataFrame(rows)
    out["method_rank"] = out["method"].map({m: i for i, m in enumerate(method_order)})
    out = out.sort_values(["n", "outcome", "method_rank"]).drop(columns=["method_rank"]).reset_index(drop=True)
    return out


# =============================================================================
# Experiment 1: Non-Convex Annulus/Hole Overlap Monte Carlo Study
# =============================================================================
def run_experiment_1(n_reps=200):
    print(f"=== Running Experiment 1: Non-Convex Overlap (R={n_reps} reps) ===")
    fcols = ["x1", "x2", "x3"]
    records = []

    configs = [
        (1000, 0.42, 0.65),
        (5000, 0.25, 0.42),
    ]
    method_names = [
        "No Trimming",
        "LCC (Largest Caliper)",
        "LCC (Mahalanobis)",
        "Crump (Well PS)",
        "Crump (Bad PS)",
        "Convex Hull",
        "Maximum Box",
        "CEM (5 bins)",
        "One-Class SVM",
        "Overlap Weighting",
    ]

    for n, w_inf, w_maha in configs:
        t_start = time.perf_counter()
        for r in range(n_reps):
            seed = 1000 * n + r
            df, X = generate_simulation_data(n=n, seed=seed)
            df = fit_propensity_scores(df, fcols)

            methods = [
                ("No Trimming", lambda d, x: (d, np.ones(len(d), dtype=bool)), False),
                ("LCC (Largest Caliper)", lambda d, x: run_lcc(d, x, omega=w_inf, metric="largest_caliper", size_metric="satt"), False),
                ("LCC (Mahalanobis)", lambda d, x: run_lcc(d, x, omega=w_maha, metric="mahalanobis", size_metric="satt"), False),
                ("Crump (Well PS)", lambda d, x: run_crump_trimming(d, "e_hat_well", 0.10), False),
                ("Crump (Bad PS)", lambda d, x: run_crump_trimming(d, "e_hat_bad", 0.10), False),
                ("Convex Hull", lambda d, x: run_convex_hull(d, x), False),
                ("Maximum Box", lambda d, x: run_maximum_box(d, x), False),
                ("CEM (5 bins)", lambda d, x: run_cem(d, n_bins=5), False),
                ("One-Class SVM", lambda d, x: run_one_class_svm_support(d, x), False),
                ("Overlap Weighting", lambda d, x: run_overlap_weighting(d, "e_hat_well"), True),
            ]

            satt_homo_full = float(df.loc[df["T"] == 1, "tau_true_homo"].mean())
            satt_hetero_full = float(df.loc[df["T"] == 1, "tau_true_hetero"].mean())

            for m_name, fn, is_ow in methods:
                t0 = time.perf_counter()
                df_sub, _ = fn(df, X)
                dt = time.perf_counter() - t0

                for outcome, y_col, true_col, satt_full in [
                    ("Homogeneous", "Y_homo", "tau_true_homo", satt_homo_full),
                    ("Heterogeneous", "Y_hetero", "tau_true_hetero", satt_hetero_full),
                ]:
                    res = _evaluate_subset(df_sub, fcols, y_col, true_col, is_ow=is_ow)
                    res.update({
                        "n": n,
                        "rep": r,
                        "outcome": outcome,
                        "method": m_name,
                        "runtime_s": dt,
                        "true_satt_full": satt_full,
                    })
                    records.append(res)
        print(f"  Finished n={n} in {time.perf_counter() - t_start:.1f}s")

    summary = _aggregate_mc(records, method_names)
    summary.to_csv(os.path.join(RES_DIR, "exp1_nonconvex_mc.csv"), index=False)
    print(summary[["n", "outcome", "method", "n_ret", "n_tr", "true_csatt", "ols_mis_rmse", "nn_maha_rmse", "nn_ps_well_rmse", "runtime_ms"]].to_string(index=False))

    # Plot 1: Visual comparison of common support regions in (x1, x2) slice for n=10000
    df_vis, X_vis = generate_simulation_data(n=10000, seed=42)
    df_vis = fit_propensity_scores(df_vis, fcols)
    slice_mask = np.abs(df_vis["x3"].values) <= 1.0  # cross-section near x3=0 to reveal the 3D hole clearly

    vis_methods = [
        ("Original Sample (|x3|<=1)", lambda d, x: (d, np.ones(len(d), dtype=bool))),
        ("LCC (Largest Caliper, w=0.22)", lambda d, x: run_lcc(d, x, omega=0.22, metric="largest_caliper")),
        ("Crump Trimming (Well PS)", lambda d, x: run_crump_trimming(d, "e_hat_well", 0.10)),
        ("Crump Trimming (Bad PS)", lambda d, x: run_crump_trimming(d, "e_hat_bad", 0.10)),
        ("Convex Hull (King & Zeng)", lambda d, x: run_convex_hull(d, x)),
        ("Maximum Box (Fogarty et al.)", lambda d, x: run_maximum_box(d, x)),
        ("CEM (5 quantile bins)", lambda d, x: run_cem(d, n_bins=5)),
        ("One-Class SVM (RBF)", lambda d, x: run_one_class_svm_support(d, x)),
    ]

    fig, axes = plt.subplots(2, 4, figsize=(15, 7.6), sharex=True, sharey=True)
    for ax, (title, fn) in zip(axes.flat, vis_methods):
        _, mask = fn(df_vis, X_vis)
        keep = mask & slice_mask
        sub = df_vis[keep]
        ctrl = sub[sub["T"] == 0]
        tr = sub[sub["T"] == 1]
        ax.scatter(ctrl["x1"], ctrl["x2"], c="#1f77b4", s=6, alpha=0.45, label="Control (T=0)", rasterized=True)
        ax.scatter(tr["x1"], tr["x2"], c="#d62728", s=7, alpha=0.55, label="Treated (T=1)", rasterized=True)
        n_tot_m = int(mask.sum())
        n_tr_m = int(df_vis.loc[mask, "T"].sum())
        ax.set_title(f"{title}\n(N={n_tot_m}, N1={n_tr_m})", fontsize=9.5)
        ax.set_xlim(-4.2, 4.2)
        ax.set_ylim(-4.2, 4.2)
        ax.grid(alpha=0.2, linestyle="--")

    for ax in axes[1, :]:
        ax.set_xlabel("$x_1$")
    for ax in axes[:, 0]:
        ax.set_ylabel("$x_2$")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, frameon=True, bbox_to_anchor=(0.5, 0.995))
    fig.suptitle("Selected Common Support Regions in Cross-Section ($|x_3| \\leq 1$, $n=10{,}000$)", y=1.03, fontsize=12)
    plt.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "sim_nonconvex_regions.pdf"), bbox_inches="tight")
    fig.savefig(os.path.join(FIG_DIR, "sim_nonconvex_regions.png"), bbox_inches="tight")
    plt.close(fig)

    # Plot 2: RMSE comparison bar chart for n=5000 (Homogeneous vs Heterogeneous)
    sub5 = summary[(summary["n"] == 5000) & (summary["method"] != "Overlap Weighting")].copy()
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), sharey=False)
    for ax, out_type in zip(axes, ["Homogeneous", "Heterogeneous"]):
        d_o = sub5[sub5["outcome"] == out_type]
        x_pos = np.arange(len(d_o))
        w_bar = 0.25
        ax.bar(x_pos - w_bar, d_o["ols_mis_rmse"], width=w_bar, label="Misspecified OLS", color="#4c72b0")
        ax.bar(x_pos, d_o["nn_maha_rmse"], width=w_bar, label="1:1 NN Match (Mahalanobis)", color="#dd8452")
        ax.bar(x_pos + w_bar, d_o["nn_ps_well_rmse"], width=w_bar, label="1:1 NN Match (Propensity)", color="#55a868")
        ax.set_xticks(x_pos)
        ax.set_xticklabels(d_o["method"], rotation=32, ha="right", fontsize=8.5)
        ax.set_ylabel("RMSE (vs. CSATT)")
        ax.set_title(f"{out_type} Treatment Effect ($n=5{{,}}000$, $R={n_reps}$)")
        ax.grid(axis="y", alpha=0.25, linestyle="--")
        ax.legend(frameon=True, fontsize=8)
    plt.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "sim_mc_rmse.pdf"), bbox_inches="tight")
    fig.savefig(os.path.join(FIG_DIR, "sim_mc_rmse.png"), bbox_inches="tight")
    plt.close(fig)


# =============================================================================
# Experiment 2: Clustered / Multimodal Overlap Monte Carlo Study
# =============================================================================
def run_experiment_2(n_reps=200):
    print(f"\n=== Running Experiment 2: Clustered Overlap (R={n_reps} reps, n=2000) ===")
    fcols = ["x1", "x2"]
    records = []
    method_names = [
        "No Trimming",
        "LCC (c*=1)",
        "LCC (c*=2, Scree)",
        "Crump (Well PS)",
        "Crump (Bad PS)",
        "Convex Hull",
        "Maximum Box",
        "One-Class SVM",
    ]

    for r in range(n_reps):
        df, X = generate_clustered_data(n=2000, seed=50000 + r)
        df = fit_propensity_scores(df, fcols)
        satt_full = float(df.loc[df["T"] == 1, "tau_true_hetero"].mean())

        methods = [
            ("No Trimming", lambda d, x: (d, np.ones(len(d), dtype=bool))),
            ("LCC (c*=1)", lambda d, x: run_lcc(d, x, omega=0.40, n_components_to_keep=1)),
            ("LCC (c*=2, Scree)", lambda d, x: run_lcc(d, x, omega=0.40, n_components_to_keep=2)),
            ("Crump (Well PS)", lambda d, x: run_crump_trimming(d, "e_hat_well", 0.10)),
            ("Crump (Bad PS)", lambda d, x: run_crump_trimming(d, "e_hat_bad", 0.10)),
            ("Convex Hull", lambda d, x: run_convex_hull(d, x)),
            ("Maximum Box", lambda d, x: run_maximum_box(d, x)),
            ("One-Class SVM", lambda d, x: run_one_class_svm_support(d, x)),
        ]
        for m_name, fn in methods:
            t0 = time.perf_counter()
            df_sub, _ = fn(df, X)
            dt = time.perf_counter() - t0
            res = _evaluate_subset(df_sub, fcols, "Y_hetero", "tau_true_hetero")
            res.update({
                "n": 2000,
                "rep": r,
                "outcome": "Clustered",
                "method": m_name,
                "runtime_s": dt,
                "true_satt_full": satt_full,
            })
            records.append(res)

    summary = _aggregate_mc(records, method_names)
    summary.to_csv(os.path.join(RES_DIR, "exp2_clustered_mc.csv"), index=False)
    print(summary[["method", "n_ret", "n_tr", "true_csatt", "estimand_shift", "ols_mis_rmse", "nn_maha_rmse", "max_smd"]].to_string(index=False))

    # Plot clustered comparison on single seed
    df_c, X_c = generate_clustered_data(n=2000, seed=42)
    df_c = fit_propensity_scores(df_c, fcols)
    _, comp_df = compute_lcc_components(df_c, X_c, omega=0.40)

    fig, axes = plt.subplots(1, 4, figsize=(15.2, 3.9))
    panels = [
        ("Original Clustered Data", np.ones(len(df_c), dtype=bool)),
        ("LCC ($c^*=2$, Scree-Selected)", run_lcc(df_c, X_c, omega=0.40, n_components_to_keep=2)[1]),
        ("Convex Hull (King & Zeng)", run_convex_hull(df_c, X_c)[1]),
        ("Maximum Box (Fogarty et al.)", run_maximum_box(df_c, X_c)[1]),
    ]
    for ax, (title, m) in zip(axes, panels):
        sub = df_c[m]
        ctrl = sub[sub["T"] == 0]
        tr = sub[sub["T"] == 1]
        ax.scatter(ctrl["x1"], ctrl["x2"], c="#1f77b4", s=8, alpha=0.5, label="Control (T=0)")
        ax.scatter(tr["x1"], tr["x2"], c="#d62728", s=10, alpha=0.65, label="Treated (T=1)")
        ax.set_title(f"{title}\n(N={int(m.sum())}, N1={int(sub['T'].sum())})", fontsize=9.5)
        ax.set_xlabel("$x_1$")
        ax.set_xlim(-5.2, 5.2)
        ax.set_ylim(-2.0, 4.0)
        ax.grid(alpha=0.2, linestyle="--")
    axes[0].set_ylabel("$x_2$")
    axes[0].legend(loc="lower left", fontsize=8)
    plt.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "sim_clustered_comparison.pdf"), bbox_inches="tight")
    fig.savefig(os.path.join(FIG_DIR, "sim_clustered_comparison.png"), bbox_inches="tight")
    plt.close(fig)


# =============================================================================
# Experiment 3: Computational Scaling, Curse of Dimensionality, & Caliper Curve
# =============================================================================
def run_experiment_3():
    print("\n=== Running Experiment 3: Scaling & Sensitivity Diagnostics ===")
    # 3A: Runtime scaling across sample size n
    n_grid = [500, 1000, 2500, 5000, 10000, 25000, 50000]
    scale_rows = []
    for n in n_grid:
        df, X = generate_simulation_data(n=n, seed=42)
        for m_name, fn in [
            ("LCC (Largest Caliper)", lambda: run_lcc(df, X, omega=0.25)),
            ("LCC (Mahalanobis)", lambda: run_lcc(df, X, omega=0.45, metric="mahalanobis")),
            ("Convex Hull", lambda: run_convex_hull(df, X)),
            ("Maximum Box", lambda: run_maximum_box(df, X)),
            ("CEM (5 bins)", lambda: run_cem(df, n_bins=5)),
            ("One-Class SVM", lambda: run_one_class_svm_support(df, X) if n <= 25000 else (None, None)),
        ]:
            t0 = time.perf_counter()
            res, _ = fn()
            dt = time.perf_counter() - t0 if res is not None else np.nan
            scale_rows.append({"n": n, "method": m_name, "runtime_s": dt})
    df_scale = pd.DataFrame(scale_rows)
    df_scale.to_csv(os.path.join(RES_DIR, "exp3_runtime_scaling.csv"), index=False)
    print(df_scale.pivot(index="n", columns="method", values="runtime_s").round(4))

    fig, ax = plt.subplots(figsize=(6.8, 4.3))
    markers = {"LCC (Largest Caliper)": "o-", "LCC (Mahalanobis)": "s-", "Convex Hull": "^--", "Maximum Box": "d:", "CEM (5 bins)": "v:", "One-Class SVM": "x--"}
    for m_name, grp in df_scale.groupby("method", sort=False):
        g = grp.dropna()
        ax.plot(g["n"], g["runtime_s"], markers.get(m_name, "o-"), label=m_name, linewidth=1.8, markersize=5)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Sample Size $n$ (log scale)")
    ax.set_ylabel("Runtime in Seconds (log scale)")
    ax.set_title("Computational Scaling Across Sample Size ($p = 3$)")
    ax.grid(True, which="both", alpha=0.25, linestyle="--")
    ax.legend(frameon=True, fontsize=8.5)
    plt.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "sim_runtime_scaling.pdf"), bbox_inches="tight")
    fig.savefig(os.path.join(FIG_DIR, "sim_runtime_scaling.png"), bbox_inches="tight")
    plt.close(fig)

    # 3B: Dimension scaling p in {3, 6, 10, 15, 20} at n=3000
    from scipy.spatial import cKDTree
    dim_rows = []
    for p in [3, 6, 10, 15, 20]:
        for rep in range(20):
            df_h, X_h = generate_highdim_data(n=3000, p=p, seed=7000 + 100 * p + rep)
            fcols_h = [f"x{j+1}" for j in range(p)]
            df_h = fit_propensity_scores(df_h, fcols_h)

            # Compute 75th percentile of treated-to-nearest-control distances for adaptive calipers
            tr_m = df_h["T"].values == 1
            d_nn_inf, _ = cKDTree(X_h[~tr_m]).query(X_h[tr_m], k=1, p=np.inf)
            w_inf_q75 = float(np.quantile(d_nn_inf, 0.75))

            cov_h = np.cov(X_h, rowvar=False) + 1e-8 * np.eye(p)
            Z_maha = X_h @ np.linalg.cholesky(np.linalg.inv(cov_h))
            d_nn_maha, _ = cKDTree(Z_maha[~tr_m]).query(Z_maha[tr_m], k=1, p=2.0)
            w_maha_q75 = float(np.quantile(d_nn_maha, 0.75))

            configs_h = [
                ("LCC (w^inf, fixed w=0.35)", lambda: run_lcc(df_h, X_h, omega=0.35, metric="largest_caliper")),
                ("LCC (w^inf, adaptive q=0.75)", lambda: run_lcc(df_h, X_h, omega=w_inf_q75, metric="largest_caliper")),
                ("LCC (Mahalanobis, adaptive q=0.75)", lambda: run_lcc(df_h, X_h, omega=w_maha_q75, metric="mahalanobis")),
                ("LCC (Propensity, w=0.01)", lambda: run_lcc(df_h, X_h, omega=0.01, metric="propensity", ps_col="e_hat_well")),
            ]
            for m_name, fn in configs_h:
                sub, _ = fn()
                n1_ret = int(sub["T"].sum()) if len(sub) > 0 else 0
                ret_rate = n1_ret / float(df_h["T"].sum())
                nn_est, _ = estimate_nn_matching_att(sub, "Y_hetero", fcols_h, metric="mahalanobis") if n1_ret >= 10 and (len(sub) - n1_ret) >= 10 else (np.nan, {})
                csatt = sub.loc[sub["T"] == 1, "tau_true_hetero"].mean() if n1_ret > 0 else np.nan
                err = nn_est - csatt if not np.isnan(nn_est) else np.nan
                dim_rows.append({"p": p, "rep": rep, "method": m_name, "treated_retention": ret_rate, "nn_err": err})
    df_dim = pd.DataFrame(dim_rows)
    df_dim_agg = df_dim.groupby(["p", "method"], sort=False).agg(
        treated_retention=("treated_retention", "mean"),
        nn_rmse=("nn_err", lambda s: np.sqrt(np.mean(np.square(s.dropna()))) if len(s.dropna()) > 0 else np.nan),
    ).reset_index()
    df_dim_agg.to_csv(os.path.join(RES_DIR, "exp3_dimension_scaling.csv"), index=False)
    print("\nDimension scaling:")
    print(df_dim_agg.to_string(index=False))

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2))
    for m_name, grp in df_dim_agg.groupby("method", sort=False):
        axes[0].plot(grp["p"], grp["treated_retention"] * 100, "o-", label=m_name, linewidth=1.7)
        axes[1].plot(grp["p"], grp["nn_rmse"], "o-", label=m_name, linewidth=1.7)
    axes[0].set_xlabel("Covariate Dimension $p$")
    axes[0].set_ylabel("Retained Treated Units (%)")
    axes[0].set_title("Treated Retention vs. Dimension $p$ ($n=3{,}000$)")
    axes[0].grid(alpha=0.25, linestyle="--")
    axes[1].set_xlabel("Covariate Dimension $p$")
    axes[1].set_ylabel("1:1 NN Match RMSE")
    axes[1].set_title("Estimation RMSE vs. Dimension $p$ ($n=3{,}000$)")
    axes[1].grid(alpha=0.25, linestyle="--")
    axes[1].legend(frameon=True, fontsize=8)
    plt.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "sim_dimension_scaling.pdf"), bbox_inches="tight")
    fig.savefig(os.path.join(FIG_DIR, "sim_dimension_scaling.png"), bbox_inches="tight")
    plt.close(fig)

    # 3C: Caliper omega trade-off diagnostic curve for Scenario A (n=5000)
    df_d, X_d = generate_simulation_data(n=5000, seed=42)
    omega_grid = np.linspace(0.15, 0.70, 23)
    diag_rows = []
    for w in omega_grid:
        sub, _, info = run_lcc(df_d, X_d, omega=w, metric="largest_caliper", return_info=True)
        n1_ret = int(sub["T"].sum()) if len(sub) > 0 else 0
        n_comp = len(info["components"])
        ols_mis = estimate_ols_att(sub, "Y_hetero", ["x1", "x2", "x3"], False) if n1_ret >= 10 else np.nan
        csatt = sub.loc[sub["T"] == 1, "tau_true_hetero"].mean() if n1_ret > 0 else np.nan
        diag_rows.append({
            "omega": w,
            "treated_pct": 100.0 * n1_ret / df_d["T"].sum(),
            "n_components": n_comp,
            "ols_abs_err": abs(ols_mis - csatt) if not np.isnan(ols_mis) else np.nan,
        })
    df_diag = pd.DataFrame(diag_rows)
    df_diag.to_csv(os.path.join(RES_DIR, "exp3_omega_tradeoff.csv"), index=False)

    fig, ax1 = plt.subplots(figsize=(6.8, 4.2))
    l1 = ax1.plot(df_diag["omega"], df_diag["treated_pct"], "o-", color="#1f77b4", label="Retained Treated (%)")
    ax1.axvline(0.25, color="black", linestyle="--", linewidth=1.1, label="Selected $\\omega = 0.25$")
    ax1.set_xlabel("Dissimilarity Threshold $\\omega$ (Largest Caliper)")
    ax1.set_ylabel("Retained Treated Units (%)", color="#1f77b4")
    ax1.tick_params(axis="y", labelcolor="#1f77b4")
    ax1.grid(alpha=0.25, linestyle="--")

    ax2 = ax1.twinx()
    l2 = ax2.plot(df_diag["omega"], df_diag["ols_abs_err"], "s--", color="#d62728", label="Misspecified OLS |Error|")
    ax2.set_ylabel("Misspecified OLS |Error|", color="#d62728")
    ax2.tick_params(axis="y", labelcolor="#d62728")

    lines = l1 + l2
    labels = [l.get_label() for l in lines]
    ax1.legend(lines, labels, loc="center right", frameon=True, fontsize=8.5)
    ax1.set_title("Threshold Diagnostic: Retention vs. Extrapolation Error ($n=5{,}000$)")
    plt.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "sim_omega_tradeoff.pdf"), bbox_inches="tight")
    fig.savefig(os.path.join(FIG_DIR, "sim_omega_tradeoff.png"), bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    run_experiment_1(n_reps=200)
    run_experiment_2(n_reps=200)
    run_experiment_3()
    print("\nAll simulation experiments completed successfully.")
