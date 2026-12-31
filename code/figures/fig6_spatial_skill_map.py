import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import Ridge

inputs = np.load("model_inputs_may1_05deg.npy")
targets = np.load("model_targets_may1_05deg.npy")
years = np.load("model_years_may1_05deg.npy")

X = inputs.mean(axis=1)            # (23, 23, 78, 15)
X_flat = X.reshape(23, -1, 15)
y_flat = targets.reshape(23, -1)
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

# Per-cell skill
cell_skill = np.full(X_flat.shape[1], np.nan)
for cell in range(X_flat.shape[1]):
    valid = m_flat[test_idx, cell] & ~np.isnan(preds[test_idx, cell])
    if valid.sum() < 2:
        continue
    err = preds[test_idx, cell][valid] - y_flat[test_idx, cell][valid]
    rmse = np.sqrt(np.mean(err**2))
    clim = np.sqrt(np.mean(y_flat[test_idx, cell][valid]**2))
    cell_skill[cell] = 1 - rmse / clim

skill_map = cell_skill.reshape(23, 78)

plt.figure(figsize=(7, 5))
im = plt.imshow(skill_map, origin="lower", cmap="RdBu_r", vmin=-0.5, vmax=0.5)
plt.colorbar(im, label="Skill score (1 − RMSE/RMSE_clim)")
plt.title("Per-cell ridge regression skill at 0.5° (test years 2022–2025)")
plt.xlabel("Longitude index")
plt.ylabel("Latitude index")
plt.tight_layout()
plt.savefig("fig6_spatial_skill_map.png", dpi=300)
print("Saved fig6_spatial_skill_map.png")
