import numpy as np
# -----------------------------------------------------------------------------
# Method 4: Fogarty et al. (2016) Maximum Box Overlap
# -----------------------------------------------------------------------------
def run_maximum_box(df, X, quantiles=(0.05, 0.95)):
    """Computes an axis-aligned hyper-rectangle [a_p, b_p] over overlap range."""
    low_q, high_q = quantiles
    bounds_tr = np.percentile(X[df['T'] == 1], [low_q * 100, high_q * 100], axis=0)
    bounds_ctrl = np.percentile(X[df['T'] == 0], [low_q * 100, high_q * 100], axis=0)
    
    # Intersecting box boundaries across covariates
    a_p = np.maximum(bounds_tr[0], bounds_ctrl[0])
    b_p = np.minimum(bounds_tr[1], bounds_ctrl[1])
    
    mask = np.all((X >= a_p) & (X <= b_p), axis=1)
    return df[mask].copy(), mask