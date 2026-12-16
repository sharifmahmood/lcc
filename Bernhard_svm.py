import numpy as np
from sklearn.svm import OneClassSVM

# Modern Method 2: One-Class SVM Density Support
# -----------------------------------------------------------------------------
def run_one_class_svm_support(df, X, nu=0.05, kernel='rbf'):
    treated_mask = df['T'] == 1
    control_mask = df['T'] == 0
    
    X_tr = X[treated_mask]
    X_ctrl = X[control_mask]
    
    # Fit One-Class SVM on Control group
    oc_svm_ctrl = OneClassSVM(nu=nu, kernel=kernel, gamma='scale')
    oc_svm_ctrl.fit(X_ctrl)
    inside_ctrl_support = oc_svm_ctrl.predict(X_tr) == 1  # 1 = inliers, -1 = outliers
    
    # Fit One-Class SVM on Treated group
    oc_svm_tr = OneClassSVM(nu=nu, kernel=kernel, gamma='scale')
    oc_svm_tr.fit(X_tr)
    inside_tr_support = oc_svm_tr.predict(X_ctrl) == 1
    
    mask = np.zeros(len(df), dtype=bool)
    mask[treated_mask] = inside_ctrl_support
    mask[control_mask] = inside_tr_support
    
    return df[mask].copy(), mask
