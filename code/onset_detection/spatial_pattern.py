
import os
import numpy as np
import xarray as xr

# ============================================================
# 1. Check the plot file exists
# ============================================================
plot_file = "onset_025deg_check.png"
if os.path.exists(plot_file):
    print(f"Plot exists: {plot_file} ({os.path.getsize(plot_file)/1024:.1f} KB)")
else:
    print(f"Plot NOT found: {plot_file}")

# ============================================================
# 2. Load onset labels and latitude coordinate
# ============================================================
onset = np.load("onset_labels_025deg_wmo.npy")  # (23, 61, 157)
print("\nOnset shape:", onset.shape)

ds = xr.open_dataset("unified_west_africa_2003_2025_cropped.nc")
lat = ds.latitude.values
lon = ds.longitude.values
print("Lat range:", lat.min(), "to", lat.max())
print("Lon range:", lon.min(), "to", lon.max())

# ============================================================
# 3. Overall statistics
# ============================================================
valid = ~np.isnan(onset)
print("\n=== Overall ===")
print("Total cells:", onset.shape[1] * onset.shape[2])
print("Ocean (always NaN):", int((valid.sum(axis=0) == 0).sum()))
print("Land (ever valid):", int((valid.sum(axis=0) > 0).sum()))
print("Valid cells per year (mean):", valid.sum(axis=(1, 2)).mean())
print("Onset day range:", np.nanmin(onset), "to", np.nanmax(onset))
print("Mean onset day:", np.nanmean(onset))

# ============================================================
# 4. Latitude-band means (expected northward gradient)
# ============================================================
print("\n=== Latitude bands ===")
bands = [(4.5, 8), (8, 12), (12, 16), (16, 19.5)]
for lo, hi in bands:
    sel = (lat >= lo) & (lat < hi)
    vals = onset[:, sel, :]
    mean_onset = np.nanmean(vals)
    valid_frac = (~np.isnan(vals)).mean()
    print(f"Lat {lo:4.1f}-{hi:4.1f}: mean onset = {mean_onset:6.1f} days, "
          f"valid fraction = {valid_frac:.2f}")

# ============================================================
# 5. Longitude-band means (west-east gradient, optional)
# ============================================================
print("\n=== Longitude bands ===")
lon_bands = [(-19.5, -10), (-10, 0), (0, 10), (10, 19.5)]
for lo, hi in lon_bands:
    sel = (lon >= lo) & (lon < hi)
    vals = onset[:, :, sel]
    mean_onset = np.nanmean(vals)
    valid_frac = (~np.isnan(vals)).mean()
    print(f"Lon {lo:5.1f}-{hi:5.1f}: mean onset = {mean_onset:6.1f} days, "
          f"valid fraction = {valid_frac:.2f}")

# ============================================================
# 6. Per-year summary
# ============================================================
print("\n=== Per-year summary ===")
years = range(2003, 2026)
for yi, year in enumerate(years):
    n_valid = valid[yi].sum()
    mean_day = np.nanmean(onset[yi])
    print(f"{year}: {n_valid:5d} valid cells, mean onset = {mean_day:6.1f} days")

# ============================================================
# 7. Interannual variability per cell (std over years)
# ============================================================
cell_std = np.nanstd(onset, axis=0)
print("\n=== Interannual variability ===")
print("Mean std over land cells:", np.nanmean(cell_std))
print("Min std:", np.nanmin(cell_std), "Max std:", np.nanmax(cell_std))

# ============================================================
# 8. Save a compact summary to text
# ============================================================
with open("onset_spatial_summary.txt", "w") as f:
    f.write("Onset spatial pattern summary\n")
    f.write("============================\n\n")
    f.write(f"Shape: {onset.shape}\n")
    f.write(f"Valid cells/year mean: {valid.sum(axis=(1,2)).mean():.1f}\n")
    f.write(f"Onset range: {np.nanmin(onset):.1f} to {np.nanmax(onset):.1f}\n")
    f.write(f"Mean onset: {np.nanmean(onset):.1f}\n\n")
    f.write("Latitude bands:\n")
    for lo, hi in bands:
        sel = (lat >= lo) & (lat < hi)
        vals = onset[:, sel, :]
        f.write(f"  {lo:.1f}-{hi:.1f}: mean={np.nanmean(vals):.1f}, "
                f"valid_frac={(~np.isnan(vals)).mean():.2f}\n")

print("\nSaved onset_spatial_summary.txt")
