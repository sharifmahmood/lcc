import numpy as np

def run_overlap_weighting(df, ps_col='e_hat_well'):
    """
    Computes Overlap Weights (ATO): w_i = 1 - e(X_i) for T=1, e(X_i) for T=0.
    Retains all units with continuous weighting.
    """
    ps = df[ps_col].values
    T = df['T'].values
    
    weights = np.where(T == 1, 1.0 - ps, ps)
    df_ow = df.copy()
    df_ow['ow_weight'] = weights
    
    mask = np.ones(len(df), dtype=bool)
    return df_ow, mask

# def run_overlap_weighting(df, ps_col='e_hat_well'):
#     """
#     Computes Average Treatment Effect on Overlap Population (ATO) using continuous weights.
#     Treated weights: w_i = 1 - e(x_i)
#     Control weights: w_i = e(x_i)
#     """
#     ps = df[ps_col].values
#     T = df['T'].values
    
#     # Calculate overlap weights
#     weights = np.where(T == 1, 1.0 - ps, ps)
#     df_ow = df.copy()
#     df_ow['ow_weight'] = weights
    
#     # Weighted ATO Estimator for outcomes
#     w_tr = df_ow[df_ow['T'] == 1]['ow_weight']
#     w_ctrl = df_ow[df_ow['T'] == 0]['ow_weight']
    
#     y_tr = df_ow[df_ow['T'] == 1]['Y_hetero']
#     y_ctrl = df_ow[df_ow['T'] == 0]['Y_hetero']
    
#     ato_estimate = (np.sum(w_tr * y_tr) / np.sum(w_tr)) - (np.sum(w_ctrl * y_ctrl) / np.sum(w_ctrl))
    
#     # Retains all units (smooth weighting rather than sample dropping)
#     mask = np.ones(len(df), dtype=bool)
#     return df_ow, mask, ato_estimate