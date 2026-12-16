import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components


def _build_bipartite_edges(X_tr, X_ctrl, omega, metric="largest_caliper", calipers=None, ps_tr=None, ps_ctrl=None):
    """Find all (treated_local_idx, control_local_idx) pairs with dissimilarity <= omega."""
    n_tr = len(X_tr)
    n_ctrl = len(X_ctrl)
    if n_tr == 0 or n_ctrl == 0:
        return np.array([], dtype=int), np.array([], dtype=int)

    if metric == "propensity":
        if ps_tr is None or ps_ctrl is None:
            raise ValueError("ps_tr and ps_ctrl must be provided for propensity metric.")
        tree_tr = cKDTree(ps_tr.reshape(-1, 1))
        tree_ctrl = cKDTree(ps_ctrl.reshape(-1, 1))
        adj_lists = tree_tr.query_ball_tree(tree_ctrl, r=omega, p=1.0)
        rows = np.repeat(np.arange(n_tr), [len(nbrs) for nbrs in adj_lists])
        cols = np.concatenate(adj_lists).astype(int) if rows.size > 0 else np.array([], dtype=int)
        return rows, cols

    if metric == "largest_caliper":
        if calipers is None:
            calipers = np.ones(X_tr.shape[1], dtype=float)
        Z_tr = X_tr / calipers
        Z_ctrl = X_ctrl / calipers
        p_norm = np.inf
        cdist_metric = "chebyshev"
    elif metric == "euclidean":
        Z_tr = X_tr
        Z_ctrl = X_ctrl
        p_norm = 2.0
        cdist_metric = "euclidean"
    elif metric == "std_euclidean":
        stds = np.std(np.vstack([X_tr, X_ctrl]), axis=0)
        stds = np.where(stds < 1e-12, 1.0, stds)
        Z_tr = X_tr / stds
        Z_ctrl = X_ctrl / stds
        p_norm = 2.0
        cdist_metric = "euclidean"
    elif metric == "mahalanobis":
        X_all = np.vstack([X_tr, X_ctrl])
        cov = np.cov(X_all, rowvar=False)
        if cov.ndim == 0:
            cov = np.array([[float(cov)]])
        cov_reg = cov + 1e-8 * np.eye(cov.shape[0])
        inv_cov = np.linalg.inv(cov_reg)
        L = np.linalg.cholesky(inv_cov)
        Z_tr = X_tr @ L
        Z_ctrl = X_ctrl @ L
        p_norm = 2.0
        cdist_metric = "euclidean"
    else:
        raise ValueError(f"Unknown metric: {metric}")

    dim = Z_tr.shape[1]
    # Use cKDTree in low/moderate dimensions for O(n log n) scaling; chunked cdist in high dimensions
    if dim <= 10:
        tree_tr = cKDTree(Z_tr)
        tree_ctrl = cKDTree(Z_ctrl)
        adj_lists = tree_tr.query_ball_tree(tree_ctrl, r=omega, p=p_norm)
        lengths = [len(nbrs) for nbrs in adj_lists]
        total_edges = sum(lengths)
        if total_edges == 0:
            return np.array([], dtype=int), np.array([], dtype=int)
        rows = np.repeat(np.arange(n_tr, dtype=int), lengths)
        cols = np.concatenate([np.asarray(nbrs, dtype=int) for nbrs in adj_lists if len(nbrs) > 0])
        return rows, cols
    else:
        rows_list = []
        cols_list = []
        block_size = 512
        for start in range(0, n_tr, block_size):
            end = min(start + block_size, n_tr)
            d_block = cdist(Z_tr[start:end], Z_ctrl, metric=cdist_metric)
            r_idx, c_idx = np.where(d_block <= omega)
            if r_idx.size > 0:
                rows_list.append(r_idx + start)
                cols_list.append(c_idx)
        if not rows_list:
            return np.array([], dtype=int), np.array([], dtype=int)
        return np.concatenate(rows_list), np.concatenate(cols_list)


def compute_lcc_components(
    df,
    X,
    omega=0.5,
    calipers=None,
    metric="largest_caliper",
    size_metric="satt",
    ps_col=None,
    min_treated=1,
    min_control=1,
):
    """
    Construct the bipartite bottleneck subgraph BG_omega and compute connected components
    ordered by size S_Q.
    """
    T_vals = df["T"].values.astype(int)
    treated_idx = np.where(T_vals == 1)[0]
    control_idx = np.where(T_vals == 0)[0]
    n_total = len(df)

    X_arr = np.asarray(X, dtype=float)
    ps_tr = df[ps_col].values[treated_idx] if ps_col is not None else None
    ps_ctrl = df[ps_col].values[control_idx] if ps_col is not None else None

    row_local, col_local = _build_bipartite_edges(
        X_arr[treated_idx],
        X_arr[control_idx],
        omega=omega,
        metric=metric,
        calipers=calipers,
        ps_tr=ps_tr,
        ps_ctrl=ps_ctrl,
    )

    if row_local.size == 0:
        labels = np.arange(n_total)
        return labels, pd.DataFrame(columns=["comp_id", "n_treated", "n_control", "n_total", "size"])

    full_rows = treated_idx[row_local]
    full_cols = control_idx[col_local]
    adj_rows = np.concatenate([full_rows, full_cols])
    adj_cols = np.concatenate([full_cols, full_rows])
    data = np.ones(len(adj_rows), dtype=bool)

    graph = csr_matrix((data, (adj_rows, adj_cols)), shape=(n_total, n_total))
    n_comp, labels = connected_components(csgraph=graph, directed=False, return_labels=True)

    # Aggregate treated and control counts per component via bincount (fast O(n))
    n_tr_comp = np.bincount(labels, weights=T_vals, minlength=n_comp).astype(int)
    n_tot_comp = np.bincount(labels, minlength=n_comp).astype(int)
    n_ctrl_comp = n_tot_comp - n_tr_comp

    valid = (n_tr_comp >= min_treated) & (n_ctrl_comp >= min_control)
    comp_ids = np.where(valid)[0]
    if comp_ids.size == 0:
        return labels, pd.DataFrame(columns=["comp_id", "n_treated", "n_control", "n_total", "size"])

    if size_metric == "satt":
        sizes = n_tr_comp[comp_ids]
    elif size_metric == "sate":
        sizes = n_tot_comp[comp_ids]
    else:
        raise ValueError(f"Unknown size_metric: {size_metric}")

    comp_df = pd.DataFrame(
        {
            "comp_id": comp_ids,
            "n_treated": n_tr_comp[comp_ids],
            "n_control": n_ctrl_comp[comp_ids],
            "n_total": n_tot_comp[comp_ids],
            "size": sizes,
        }
    ).sort_values(["size", "n_total"], ascending=[False, False], kind="mergesort").reset_index(drop=True)

    return labels, comp_df


def run_lcc(
    df,
    X,
    omega=0.5,
    calipers=None,
    n_components_to_keep=1,
    metric="largest_caliper",
    size_metric="satt",
    ps_col=None,
    min_treated=1,
    min_control=1,
    return_info=False,
):
    """Largest Connected Components (LCC) algorithm using bipartite bottleneck subgraphs."""
    labels, comp_df = compute_lcc_components(
        df,
        X,
        omega=omega,
        calipers=calipers,
        metric=metric,
        size_metric=size_metric,
        ps_col=ps_col,
        min_treated=min_treated,
        min_control=min_control,
    )

    if comp_df.empty:
        mask = np.zeros(len(df), dtype=bool)
    else:
        top_components = comp_df["comp_id"].values[:n_components_to_keep]
        mask = np.isin(labels, top_components)

    df_out = df[mask].copy()
    df_out["lcc_component"] = labels[mask]

    if return_info:
        return df_out, mask, {"labels": labels, "components": comp_df}
    return df_out, mask
