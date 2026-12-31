import numpy as np
import xarray as xr
import matplotlib.pyplot as plt

ds = xr.open_dataset("unified_west_africa_2003_2025_cropped.nc")
lat = ds.latitude.values
lon = ds.longitude.values

# Restrict to study domain lat 4.5-16
lat_mask = (lat >= 4.5) & (lat <= 16.0)
ds = ds.isel(latitude=np.where(lat_mask)[0])
lat = ds.latitude.values

# CHIRPS precipitation climatology
precip_clim = np.nanmean(ds.chirps_precip.values, axis=0)

# Onset climatology from 0.25° labels
onset = np.load("onset_labels_025deg_wmo.npy")  # (23, 61, 157)
onset_restricted = onset[:, np.where(lat_mask)[0], :]
onset_clim = np.nanmean(onset_restricted, axis=0)

fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

im0 = axes[0].imshow(precip_clim, origin="lower", cmap="Blues",
                     extent=[lon.min(), lon.max(), lat.min(), lat.max()])
axes[0].set_title("(a) CHIRPS mean daily precipitation (mm/day)")
axes[0].set_xlabel("Longitude (°E)")
axes[0].set_ylabel("Latitude (°N)")
plt.colorbar(im0, ax=axes[0], shrink=0.8)

im1 = axes[1].imshow(onset_clim, origin="lower", cmap="viridis",
                     extent=[lon.min(), lon.max(), lat.min(), lat.max()])
axes[1].set_title("(b) Mean monsoon onset day (day of year)")
axes[1].set_xlabel("Longitude (°E)")
axes[1].set_ylabel("Latitude (°N)")
plt.colorbar(im1, ax=axes[1], shrink=0.8)

# Mark Sahel region (lat 10-16)
for ax in axes:
    ax.axhline(10, color="red", linestyle="--", linewidth=1)
    ax.text(-19, 10.3, "Sahel (10–16°N)", color="red", fontsize=8)

plt.tight_layout()
plt.savefig("fig1_study_domain.png", dpi=300)
print("Saved fig1_study_domain.png")
