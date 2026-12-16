import numpy as np
import pandas as pd
# -----------------------------------------------------------------------------
# Method 2: Crump et al. (2009) Propensity Score Trimming
# -----------------------------------------------------------------------------
def run_crump_trimming(df, ps_col='e_hat_well', alpha=0.10):
    """Trims units where e_hat(x) is outside [alpha, 1 - alpha]."""
    ps = df[ps_col].values
    mask = (ps >= alpha) & (ps <= 1.0 - alpha)
    return df[mask].copy(), mask
