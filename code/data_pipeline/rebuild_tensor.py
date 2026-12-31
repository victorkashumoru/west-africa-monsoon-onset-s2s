import numpy as np
import xarray as xr
import pandas as pd

# ============================================================
# 1. Load coarsened dataset and onset labels
# ============================================================
print("Loading 0.5° dataset...")
ds = xr.open_dataset("unified_west_africa_2003_2025_05deg.nc")
onset = np.load("onset_labels_05deg_wmo.npy")  # (23, nlat_c, nlon_c)

times = pd.DatetimeIndex(ds.time.values)
lat = ds.latitude.values
lon = ds.longitude.values
years = np.arange(2003, 2026)

# ============================================================
# 2. Variables (same 15)
# ============================================================
vars_list = [
    "tp", "u10", "v10", "t2m", "d2m", "msl", "blh",
    "u850", "v850", "q850", "t850",
    "aod550", "duaod550", "omaod550",
    "chirps_precip",
]
n_vars = len(vars_list)
data = np.stack([ds[v].values for v in vars_list], axis=-1)
print("Data tensor shape:", data.shape)

# ============================================================
# 3. Climatology and anomaly target
# ============================================================
clim_onset = np.nanmean(onset, axis=0)
onset_anom = onset - clim_onset[None, :, :]

# ============================================================
# 4. Build May 1 input windows (April 1-30)
# ============================================================
INPUT_DAYS = 30
inputs, targets, masks, year_list = [], [], [], []

for yi, year in enumerate(years):
    target = onset_anom[yi]
    mask = ~np.isnan(onset[yi])

    start_date = pd.Timestamp(f"{year}-04-01")
    end_date = pd.Timestamp(f"{year}-04-30")
    win_mask = (times >= start_date) & (times <= end_date)
    n_days = win_mask.sum()
    if n_days != INPUT_DAYS:
        print(f"  Warning: {year} window has {n_days} days")

    inp = data[win_mask]
    inputs.append(inp)
    targets.append(target)
    masks.append(mask)
    year_list.append(year)

inputs = np.stack(inputs, axis=0)
targets = np.stack(targets, axis=0)
masks = np.stack(masks, axis=0)
year_list = np.array(year_list)

print("Inputs:", inputs.shape, "Targets:", targets.shape)

# ============================================================
# 5. Normalize using training years
# ============================================================
train_mask_yr = year_list <= 2018
train_inputs = inputs[train_mask_yr]
mean = np.nanmean(train_inputs, axis=(0, 1, 2, 3), keepdims=True)
std = np.nanstd(train_inputs, axis=(0, 1, 2, 3), keepdims=True)
std = np.where(std == 0, 1.0, std)
inputs_norm = (inputs - mean) / std

# ============================================================
# 6. Save 0.5° May 1 tensors
# ============================================================
np.save("model_inputs_may1_05deg.npy", inputs_norm.astype(np.float32))
np.save("model_targets_may1_05deg.npy", targets.astype(np.float32))
np.save("model_masks_may1_05deg.npy", masks.astype(bool))
np.save("model_years_may1_05deg.npy", year_list)
print("Saved 0.5° May 1 tensors")
