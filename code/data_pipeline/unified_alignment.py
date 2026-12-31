import xarray as xr
import numpy as np
import pandas as pd

# ============================================================
# 1. CHIRPS: coarsen 0.05° -> 0.25°, flip lat to ascending
# ============================================================
print("Loading CHIRPS...")
chirps = xr.open_dataset("chirps_wa_2003_2025.nc")
chirps = chirps.rename({"lat": "latitude", "lon": "longitude"}).sortby("latitude").load()
chirps_c = chirps.coarsen(latitude=5, longitude=5, boundary="trim").mean()
chirps_c = chirps_c.rename({"precip": "chirps_precip"})
print("  CHIRPS coarse:", chirps_c.chirps_precip.shape)

# ============================================================
# 2. ERA5 single-levels: 6-hourly -> daily
# ============================================================
print("Loading ERA5 single-levels...")
era5_sl = {}
for v in ["tp", "u10", "v10", "t2m", "d2m", "msl", "blh"]:
    ds = xr.open_dataset(f"era5_wa_{v}_2003_2025.nc")
    if v == "tp":
        daily = ds[v].resample(time="1D").sum()
    else:
        daily = ds[v].resample(time="1D").mean()
    era5_sl[v] = daily.load()
    print(f"  {v}: {daily.shape}")

# ============================================================
# 3. ERA5 pressure-levels: 6-hourly -> daily mean
#    NOTE: variable inside file is "u"/"v"/"q"/"t", not "u850"
# ============================================================
print("Loading ERA5 pressure-levels...")
era5_pl = {}
for v in ["u", "v", "q", "t"]:
    ds = xr.open_dataset(f"era5_wa_{v}850_2003_2025.nc")
    daily = ds[v].resample(time="1D").mean()
    era5_pl[f"{v}850"] = daily.load()
    print(f"  {v}850: {daily.shape}")

# ============================================================
# 4. CAMS: load into memory BEFORE resample/interp (Option A)
# ============================================================
print("Loading CAMS into memory...")
cams = xr.open_dataset("cams_aod_wa_2003_2025.nc")[["aod550", "duaod550", "omaod550"]]
cams = cams.rename({"valid_time": "time"}).sortby("latitude").load()
print("  CAMS loaded, resampling to daily...")
cams_daily = cams.resample(time="1D").mean()

print("  Interpolating CAMS to 0.25° grid...")
target_lat = era5_sl["u10"].latitude
target_lon = era5_sl["u10"].longitude
cams_interp = cams_daily.interp(latitude=target_lat, longitude=target_lon)
print("  CAMS daily interp:", cams_interp.aod550.shape)

# ============================================================
# 5. Merge everything into one dataset
# ============================================================
print("Merging...")
ds = xr.Dataset()

for v, da in era5_sl.items():
    ds[v] = da

for v, da in era5_pl.items():
    ds[v] = da

for v in ["aod550", "duaod550", "omaod550"]:
    ds[v] = cams_interp[v]

chirps_c = chirps_c.sel(time=ds.time, method="nearest")
chirps_c = chirps_c.interp(latitude=target_lat, longitude=target_lon)
ds["chirps_precip"] = chirps_c.chirps_precip

print("\n=== Unified dataset ===")
print(ds)
print("\nVariables:", list(ds.data_vars))
print("Time:", ds.time.min().values, "to", ds.time.max().values)
print("Lat:", ds.latitude.min().values, "to", ds.latitude.max().values)
print("Lon:", ds.longitude.min().values, "to", ds.longitude.max().values)

ds.to_netcdf("unified_west_africa_2003_2025.nc")
print("\nSaved unified_west_africa_2003_2025.nc")
