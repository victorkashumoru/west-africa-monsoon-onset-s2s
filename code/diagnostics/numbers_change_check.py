import numpy as np

targets = np.load("model_targets_may1_05deg.npy")
years = np.load("model_years_may1_05deg.npy")
masks = np.load("model_masks_may1_05deg.npy")

train_idx = years <= 2018
test_idx = years >= 2022

# Per-cell training mean over valid training years only
train_valid = masks[train_idx]
train_mean = np.full(targets.shape[1:], np.nan)
for i in range(targets.shape[1]):
    for j in range(targets.shape[2]):
        vals = targets[train_idx, i, j][train_valid[:, i, j]]
        if len(vals) > 0:
            train_mean[i, j] = np.nanmean(vals)

# Current climatology reference (predict 0 anomaly relative to 2003-2025 mean)
test_valid = masks[test_idx]
clim_rmse_full = np.sqrt(np.mean(targets[test_idx][test_valid]**2))

# Leak-free: anomaly relative to training-period mean
targets_leakfree = targets[test_idx] - train_mean[None, :, :]
# Only evaluate where training mean is not NaN and test mask is True
valid_leakfree = test_valid & ~np.isnan(train_mean)[None, :, :]
clim_rmse_leakfree = np.sqrt(np.nanmean(targets_leakfree[valid_leakfree]**2))

print(f"Climatology RMSE (2003-2025 mean): {clim_rmse_full:.3f}")
print(f"Climatology RMSE (2003-2018 mean): {clim_rmse_leakfree:.3f}")
print(f"Difference: {abs(clim_rmse_full - clim_rmse_leakfree):.3f} days")
