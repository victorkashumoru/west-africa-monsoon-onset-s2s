import numpy as np
from sklearn.linear_model import Ridge, LogisticRegression

inputs = np.load("model_inputs_may1_05deg.npy")    # (23, 30, nlat_c, nlon_c, 15)
targets = np.load("model_targets_may1_05deg.npy")
years = np.load("model_years_may1_05deg.npy")

print("Inputs shape:", inputs.shape)

X = inputs.mean(axis=1)            # (23, nlat_c, nlon_c, 15)
X_flat = X.reshape(23, -1, 15)
y_flat = targets.reshape(23, -1)
m_flat = ~np.isnan(y_flat)

train_idx = years <= 2018
test_idx = years >= 2022

# ---------- Ridge regression ----------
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

test_valid = m_flat[test_idx] & ~np.isnan(preds[test_idx])
err = (preds[test_idx] - y_flat[test_idx])[test_valid]
ridge_rmse = np.sqrt(np.mean(err**2))
clim_rmse = np.sqrt(np.mean(y_flat[test_idx][test_valid]**2))
print(f"\n=== Ridge regression (0.5°) ===")
print(f"Ridge test RMSE: {ridge_rmse:.2f}")
print(f"Climatology test RMSE: {clim_rmse:.2f}")
print(f"Skill: {1 - ridge_rmse/clim_rmse:+.3f}")
print(f"Cells evaluated: {test_valid.sum()} / {m_flat[test_idx].sum()}")

# ---------- Classification ----------
classes = np.full_like(targets, np.nan, dtype=np.float32)
classes[targets < -10] = 0
classes[(targets >= -10) & (targets <= 10)] = 1
classes[targets > 10] = 2
y_cls = classes.reshape(23, -1)

preds_cls = np.full_like(y_cls, np.nan)
for cell in range(X_flat.shape[1]):
    tr_valid = ~np.isnan(y_cls[train_idx, cell])
    if tr_valid.sum() < 5:
        continue
    y_tr = y_cls[train_idx, cell][tr_valid]
    if len(np.unique(y_tr)) < 2:
        continue
    X_tr = X_flat[train_idx, cell, :][tr_valid]
    X_te = X_flat[test_idx, cell, :]
    clf = LogisticRegression(max_iter=200)
    clf.fit(X_tr, y_tr)
    preds_cls[test_idx, cell] = clf.predict(X_te)

test_valid_cls = ~np.isnan(y_cls[test_idx]) & ~np.isnan(preds_cls[test_idx])
acc = (preds_cls[test_idx][test_valid_cls] == y_cls[test_idx][test_valid_cls]).mean()
majority = (y_cls[test_idx][test_valid_cls] == 1).mean()
print(f"\n=== Classification (0.5°) ===")
print(f"Accuracy: {acc:.3f}")
print(f"Majority baseline: {majority:.3f}")
print(f"Skill: {acc - majority:+.3f}")
print(f"Cells evaluated: {test_valid_cls.sum()} / {np.sum(~np.isnan(y_cls[test_idx]))}")
