
import numpy as np
import xarray as xr
import pandas as pd

# ============================================================
# 1. Load unified dataset and onset labels
# ============================================================
print("Loading unified dataset...")
ds = xr.open_dataset("unified_west_africa_2003_2025_cropped.nc")
onset = np.load("onset_labels_025deg_wmo.npy")  # (23, 61, 157)

# Restrict to lat 4.5-16 first (same as before)
lat = ds.latitude.values
lat_mask = (lat >= 4.5) & (lat <= 16.0)
lat_idx = np.where(lat_mask)[0]
ds = ds.isel(latitude=lat_idx)
onset = onset[:, lat_idx, :]
print(f"Restricted 0.25° grid: lat={ds.latitude.size}, lon={ds.longitude.size}")

# ============================================================
# 2. Coarsen dataset 2x2 (0.25° -> 0.5°)
# ============================================================
print("Coarsening dataset to 0.5°...")
ds_c = ds.coarsen(latitude=2, longitude=2, boundary="trim").mean()
print(f"Coarsened grid: lat={ds_c.latitude.size}, lon={ds_c.longitude.size}")

# ============================================================
# 3. Coarsen onset labels 2x2 using nanmean
# ============================================================
print("Coarsening onset labels to 0.5°...")
onset_da = xr.DataArray(
    onset,
    dims=("year", "latitude", "longitude"),
    coords={
        "year": np.arange(2003, 2026),
        "latitude": ds.latitude.values,
        "longitude": ds.longitude.values,
    },
)
onset_c = onset_da.coarsen(latitude=2, longitude=2, boundary="trim").mean()
onset_c_np = onset_c.values  # (23, nlat_c, nlon_c)

print("Coarsened onset shape:", onset_c_np.shape)

# ============================================================
# 4. Save coarsened files
# ============================================================
ds_c.to_netcdf("unified_west_africa_2003_2025_05deg.nc")
np.save("onset_labels_05deg_wmo.npy", onset_c_np.astype(np.float32))
np.save("lat_05deg.npy", ds_c.latitude.values.astype(np.float32))
np.save("lon_05deg.npy", ds_c.longitude.values.astype(np.float32))
print("Saved 0.5° dataset and onset labels")
