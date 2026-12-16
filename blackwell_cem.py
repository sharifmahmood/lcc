import numpy as np
import pandas as pd
from scipy.spatial import Delaunay
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from sklearn.linear_model import LogisticRegression
# -----------------------------------------------------------------------------
#  Method 3: Blackwell et al. (2009) Coarsened Exact Matching (CEM)
# -----------------------------------------------------------------------------
def run_cem(df, n_bins=5):
    """Discretizes covariates into bins and keeps strata containing T=1 and T=0."""
    binned_df = df.copy()
    strata_cols = []
    for col in ['x1', 'x2', 'x3']:
        strata_col = f'{col}_bin'
        binned_df[strata_col] = pd.qcut(binned_df[col], q=n_bins, labels=False, duplicates='drop')
        strata_cols.append(strata_col)
        
    strata_counts = binned_df.groupby(strata_cols)['T'].nunique()
    valid_strata = strata_counts[strata_counts == 2].index
    
    indexed_df = binned_df.set_index(strata_cols)
    mask = indexed_df.index.isin(valid_strata)
    return df[mask].copy(), mask