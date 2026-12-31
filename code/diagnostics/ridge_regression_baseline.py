import numpy as np
from sklearn.linear_model import Ridge

inputs = np.load("model_inputs_may1.npy")    # (23, 30, 47, 157, 15)
targets = np.load("model_targets_may1.npy")
years = np.load("model_years_may1.npy")

X = inputs.mean(axis=1)            # (23, 47, 157, 15)
X_flat = X.reshape(23, -1, 15)     # (23, n_cells, 15)
y_flat = targets.reshape(23, -1)   # (23, n_cells)

m_flat = ~np.isnan(y_flat)

train_idx = years <= 2018
test_idx = years >= 2022

preds = np.full_like(y_flat, np.nan)
for cell in range(X_flat.shape[1]):
    tr_valid = m_flat[train_idx, cell]
    if tr_valid.sum() < 5:
        continue
    X_tr = X_flat[train_idx, cell, :][tr_valid]
    y_tr = y_flat[train_idx, cell][tr_valid]
    X_te = X_flat[test_idx, cell, :]
    reg = Ridge(alpha=1.0)
    reg.fit(X_tr, y_tr)
    preds[test_idx, cell] = reg.predict(X_te)

n_skipped = np.isnan(preds[test_idx]).sum()
print(f"Cells skipped: {n_skipped}")

test_valid = m_flat[test_idx] & ~np.isnan(preds[test_idx])
err = (preds[test_idx] - y_flat[test_idx])[test_valid]
ridge_rmse = np.sqrt(np.mean(err**2))
clim_rmse = np.sqrt(np.mean(y_flat[test_idx][test_valid]**2))
print(f"Ridge test RMSE (May 1 initiation): {ridge_rmse:.2f}")
print(f"Climatology test RMSE: {clim_rmse:.2f}")
print(f"Skill: {1 - ridge_rmse/clim_rmse:+.3f}")
print(f"Cells evaluated: {test_valid.sum()} / {m_flat[test_idx].sum()}")
