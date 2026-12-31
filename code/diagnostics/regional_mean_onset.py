import numpy as np
from sklearn.linear_model import Ridge

inputs = np.load("model_inputs_may1_05deg.npy")    # (23, 30, 23, 78, 15)
targets = np.load("model_targets_may1_05deg.npy")  # (23, 23, 78)
years = np.load("model_years_may1_05deg.npy")

lat = np.load("lat_05deg.npy")
sahel_mask = (lat >= 10) & (lat <= 16)
print(f"Sahel lat rows: {sahel_mask.sum()} / {len(lat)}")

# Regional mean onset anomaly per year
regional_target = np.nanmean(targets[:, sahel_mask, :], axis=(1, 2))  # (23,)
print("Regional target:", np.round(regional_target, 2))

# Regional mean input: use nanmean to ignore ocean NaNs
X = np.nanmean(inputs[:, :, sahel_mask, :, :], axis=(1, 2, 3))  # (23, 15)
print("Regional input shape:", X.shape)
print("X NaN fraction:", np.isnan(X).mean())

# If X still has NaN, replace with 0 (normalized mean)
X = np.nan_to_num(X, nan=0.0)

train_idx = years <= 2018
test_idx = years >= 2022

reg = Ridge(alpha=1.0)
reg.fit(X[train_idx], regional_target[train_idx])
preds = reg.predict(X[test_idx])

err = preds - regional_target[test_idx]
rmse = np.sqrt(np.mean(err**2))
clim_rmse = np.sqrt(np.mean(regional_target[test_idx]**2))
print(f"\nRegional mean Ridge RMSE: {rmse:.2f}")
print(f"Regional climatology RMSE: {clim_rmse:.2f}")
print(f"Skill: {1 - rmse/clim_rmse:+.3f}")

# Per-year test predictions
print("\nPer-year test predictions:")
for i, year in enumerate(years[test_idx]):
    print(f"  {year}: pred={preds[i]:+.2f}, actual={regional_target[test_idx][i]:+.2f}")
