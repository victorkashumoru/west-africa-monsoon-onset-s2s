import numpy as np
import xarray as xr
import pandas as pd
import os

# ============================================================
# 1. Load unified dataset and onset labels
# ============================================================
print("Loading unified dataset...")
ds = xr.open_dataset("unified_west_africa_2003_2025_cropped.nc")
onset = np.load("onset_labels_025deg_wmo.npy")  # (23, 61, 157)

times = pd.DatetimeIndex(ds.time.values)
lat = ds.latitude.values
lon = ds.longitude.values
years = np.arange(2003, 2026)

# ============================================================
# 2. Restrict study domain to lat 4.5-16 (same as before)
# ============================================================
lat_mask = (lat >= 4.5) & (lat <= 16.0)
lat_idx = np.where(lat_mask)[0]
ds = ds.isel(latitude=lat_idx)
onset = onset[:, lat_idx, :]
lat = ds.latitude.values
print(f"Restricted lat: {lat[0]:.2f} to {lat[-1]:.2f}, {len(lat)} lat rows")

# ============================================================
# 3. Variable list (15 predictors, same as before)
# ============================================================
vars_list = [
    "tp", "u10", "v10", "t2m", "d2m", "msl", "blh",
    "u850", "v850", "q850", "t850",
    "aod550", "duaod550", "omaod550",
    "chirps_precip",
]
n_vars = len(vars_list)
print("Variables:", n_vars)

# Stack into array: (time, lat, lon, n_vars)
data = np.stack([ds[v].values for v in vars_list], axis=-1)
print("Data tensor shape:", data.shape)

# ============================================================
# 4. Climatology and anomaly target
# ============================================================
clim_onset = np.nanmean(onset, axis=0)       # (nlat, nlon)
onset_anom = onset - clim_onset[None, :, :]  # (23, nlat, nlon)

# ============================================================
# 5. Build input windows: April 1-30, forecast initiation May 1
# ============================================================
INPUT_DAYS = 30
inputs = []
targets = []
masks = []
year_list = []

for yi, year in enumerate(years):
    target = onset_anom[yi]
    mask = ~np.isnan(onset[yi])

    # Input window: April 1 to April 30 of this year
    start_date = pd.Timestamp(f"{year}-04-01")
    end_date = pd.Timestamp(f"{year}-04-30")
    win_mask = (times >= start_date) & (times <= end_date)
    n_days = win_mask.sum()
    if n_days != INPUT_DAYS:
        print(f"  Warning: {year} window has {n_days} days, expected {INPUT_DAYS}")

    inp = data[win_mask]  # (30, nlat, nlon, 15)
    inputs.append(inp)
    targets.append(target)
    masks.append(mask)
    year_list.append(year)

inputs = np.stack(inputs, axis=0)     # (23, 30, nlat, nlon, 15)
targets = np.stack(targets, axis=0)   # (23, nlat, nlon)
masks = np.stack(masks, axis=0)       # (23, nlat, nlon)
year_list = np.array(year_list)

print("\nFinal shapes:")
print("  inputs:", inputs.shape)
print("  targets:", targets.shape)
print("  masks:", masks.shape)
print("  years:", year_list.shape)

# ============================================================
# 6. Standardize using training years only
# ============================================================
train_mask_yr = year_list <= 2018
val_mask_yr = (year_list >= 2019) & (year_list <= 2021)
test_mask_yr = year_list >= 2022

print(f"\nTrain years: {year_list[train_mask_yr]}")
print(f"Val years: {year_list[val_mask_yr]}")
print(f"Test years: {year_list[test_mask_yr]}")

train_inputs = inputs[train_mask_yr]
mean = np.nanmean(train_inputs, axis=(0, 1, 2, 3), keepdims=True)
std = np.nanstd(train_inputs, axis=(0, 1, 2, 3), keepdims=True)
std = np.where(std == 0, 1.0, std)

inputs_norm = (inputs - mean) / std
print("Normalized inputs. Mean shape:", mean.shape)

# ============================================================
# 7. Save tensors with May 1 initiation naming
# ============================================================
np.save("model_inputs_may1.npy", inputs_norm.astype(np.float32))
np.save("model_targets_may1.npy", targets.astype(np.float32))
np.save("model_masks_may1.npy", masks.astype(bool))
np.save("model_years_may1.npy", year_list)
np.save("input_mean_may1.npy", mean.astype(np.float32))
np.save("input_std_may1.npy", std.astype(np.float32))
np.save("lat_restricted_may1.npy", lat.astype(np.float32))
np.save("lon_restricted_may1.npy", lon.astype(np.float32))

print("\nSaved May 1 tensors:")
print("  model_inputs_may1.npy:", inputs_norm.shape, inputs_norm.dtype)
print("  model_targets_may1.npy:", targets.shape, targets.dtype)
print("  model_masks_may1.npy:", masks.shape, masks.dtype)
print("  model_years_may1.npy:", year_list.shape)

# ============================================================
# 8. Sanity check
# ============================================================
print("\n=== Sanity check ===")
print("Input NaN fraction:", np.isnan(inputs_norm).mean())
print("Target NaN fraction:", np.isnan(targets).mean())
print("Mask true fraction:", masks.mean())
print("Target range (valid):", np.nanmin(targets[masks]), "to", np.nanmax(targets[masks]))
print("Target mean (valid):", np.nanmean(targets[masks]))
