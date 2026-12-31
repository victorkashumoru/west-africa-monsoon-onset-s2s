import xarray as xr
import numpy as np
import pandas as pd

# Load unified dataset
ds = xr.open_dataset("unified_west_africa_2003_2025_cropped.nc")
precip = ds.chirps_precip.values  # (8401, 61, 157)
times = pd.DatetimeIndex(ds.time.values)
lat = ds.latitude.values
lon = ds.longitude.values

print("Precip shape:", precip.shape)
print("Time range:", times.min(), "to", times.max())

years = range(2003, 2026)
onset = np.full((len(years), len(lat), len(lon)), np.nan, dtype=np.float32)

for yi, year in enumerate(years):
    mask = (times.year == year)
    yr_precip = precip[mask]   # (365 or 366, 61, 157)
    n_days = yr_precip.shape[0]

    for i in range(len(lat)):
        for j in range(len(lon)):
            series = yr_precip[:, i, j]
            if np.all(np.isnan(series)):
                continue  # ocean cell

            # Find first day where 3-day cumulative >= 20 mm
            onset_day = np.nan
            for d in range(n_days - 3):
                if np.isnan(series[d:d+3]).any():
                    continue
                if np.nansum(series[d:d+3]) >= 20.0:
                    # Check next 30 days for dry spell >= 10 days with < 1 mm
                    check_end = min(d + 30, n_days)
                    dry_run = 0
                    max_dry = 0
                    for k in range(d + 3, check_end):
                        if np.isnan(series[k]) or series[k] < 1.0:
                            dry_run += 1
                            max_dry = max(max_dry, dry_run)
                        else:
                            dry_run = 0
                    if max_dry < 10:
                        onset_day = d
                        break

            if not np.isnan(onset_day):
                onset[yi, i, j] = onset_day

    print(f"Year {year} done")

# Restrict to realistic window 60-210 (as before)
onset[(onset < 60) | (onset > 210)] = np.nan

np.save("onset_labels_025deg_wmo.npy", onset)
print("Saved onset_labels_025deg_wmo.npy, shape:", onset.shape)

# Summary
valid = ~np.isnan(onset)
print("Valid cells per year (mean):", valid.sum(axis=(1, 2)).mean())
print("Onset day range:", np.nanmin(onset), "to", np.nanmax(onset))
print("Mean onset day:", np.nanmean(onset))
