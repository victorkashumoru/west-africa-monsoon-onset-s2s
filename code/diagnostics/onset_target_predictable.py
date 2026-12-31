import numpy as np

targets = np.load("model_targets_may1_05deg.npy")
years = np.load("model_years_may1_05deg.npy")
lat = np.load("lat_05deg.npy")
sahel_mask = (lat >= 10) & (lat <= 16)
regional = np.nanmean(targets[:, sahel_mask, :], axis=(1, 2))

# Lag-1 autocorrelation
r = np.corrcoef(regional[:-1], regional[1:])[0, 1]
print(f"Lag-1 autocorrelation: {r:.3f}")

# Persistence baseline for test years
test_idx = years >= 2022
test_positions = np.where(test_idx)[0]
persistence_pred = regional[test_positions - 1]
actual = regional[test_positions]

persistence_rmse = np.sqrt(np.mean((persistence_pred - actual)**2))
clim_rmse = np.sqrt(np.mean(actual**2))
print(f"Persistence RMSE: {persistence_rmse:.2f}")
print(f"Climatology RMSE: {clim_rmse:.2f}")
print(f"Persistence skill: {1 - persistence_rmse/clim_rmse:+.3f}")

print("\nPer-year:")
for i, yr in enumerate(years[test_positions]):
    print(f"  {yr}: persistence={persistence_pred[i]:+.2f}, actual={actual[i]:+.2f}")
