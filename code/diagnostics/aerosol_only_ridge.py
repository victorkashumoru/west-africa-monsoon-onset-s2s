
import numpy as np
from sklearn.linear_model import Ridge

inputs = np.load("model_inputs_may1_05deg.npy")    # (23, 30, 23, 78, 15)
targets = np.load("model_targets_may1_05deg.npy")
years = np.load("model_years_may1_05deg.npy")

# Aerosol variables are indices 11, 12, 13 in the 15-variable list
aerosol_idx = [11, 12, 13]
X_aer = inputs[:, :, :, :, aerosol_idx].mean(axis=1)  # (23, 23, 78, 3)
X_aer_flat = X_aer.reshape(23, -1, 3)
y_flat = targets.reshape(23, -1)
m_flat = ~np.isnan(y_flat)

train_idx = years <= 2018
test_idx = years >= 2022

preds = np.full_like(y_flat, np.nan)
for cell in range(X_aer_flat.shape[1]):
    tr_valid = m_flat[train_idx, cell]
    if tr_valid.sum() < 5:
        continue
    X_tr = X_aer_flat[train_idx, cell, :][tr_valid]
    y_tr = y_flat[train_idx, cell][tr_valid]
    X_te = X_aer_flat[test_idx, cell, :]
    reg = Ridge(alpha=1.0)
    reg.fit(X_tr, y_tr)
    preds[test_idx, cell] = reg.predict(X_te)

test_valid = m_flat[test_idx] & ~np.isnan(preds[test_idx])
err = (preds[test_idx] - y_flat[test_idx])[test_valid]
aer_rmse = np.sqrt(np.mean(err**2))
clim_rmse = np.sqrt(np.mean(y_flat[test_idx][test_valid]**2))
print(f"Aerosol-only Ridge RMSE: {aer_rmse:.2f}")
print(f"Climatology RMSE: {clim_rmse:.2f}")
print(f"Skill: {1 - aer_rmse/clim_rmse:+.3f}")
