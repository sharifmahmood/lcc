import numpy as np
import pandas as pd
from scipy.spatial import Delaunay

# -----------------------------------------------------------------------------
# Method 5: King et al. (2001) Convex Hull Overlap
# -----------------------------------------------------------------------------
def run_convex_hull(df, X):
    """Retains treated units inside the Convex Hull of controls (and vice versa)."""
    treated_mask = df['T'] == 1
    control_mask = df['T'] == 0
    
    X_tr = X[treated_mask]
    X_ctrl = X[control_mask]
    
    # Check if treated units lie inside Convex Hull of Control units
    hull_ctrl = Delaunay(X_ctrl)
    inside_hull_ctrl = hull_ctrl.find_simplex(X_tr) >= 0
    
    # Check if control units lie inside Convex Hull of Treated units
    hull_tr = Delaunay(X_tr)
    inside_hull_tr = hull_tr.find_simplex(X_ctrl) >= 0
    
    mask = np.zeros(len(df), dtype=bool)
    mask[treated_mask] = inside_hull_ctrl
    mask[control_mask] = inside_hull_tr
    return df[mask].copy(), mask