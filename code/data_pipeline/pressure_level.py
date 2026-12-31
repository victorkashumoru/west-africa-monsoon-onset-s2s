
import os
import time
import shutil
import xarray as xr
from obstore.store import HTTPStore
from zarr.storage import ObjectStore

# ============================================================
# CONFIGURATION — replace with your real CDS API key
# ============================================================
cdsapi_key = "0bb8943e-5489-4b55-b45a-b6ec22f4d2aa"

pressure_url = "https://arco.datastores.ecmwf.int/cadl-arco-geo-048/arco/reanalysis_era5_pressure_levels/pl/geoChunked.zarr"

vars_needed = ["u", "v", "q", "t"]

# ============================================================
# OPEN DATASET
# ============================================================
print("Opening ARCO ERA5 pressure-levels Zarr...")
http_store = HTTPStore(
    pressure_url,
    client_options={"default_headers": {"Authorization": f"Bearer {cdsapi_key}"}},
)
store = ObjectStore(http_store, read_only=True)
ds = xr.open_zarr(store)

print("Latitude ascending?", ds.latitude.values[0] < ds.latitude.values[-1])
print("Longitude ascending?", ds.longitude.values[0] < ds.longitude.values[-1])

# Subset West Africa and 850 hPa.
# NOTE: the level coordinate is named "pressureLevel" (not "level").
wa = ds.sel(
    latitude=slice(4, 20),
    longitude=slice(-20, 20),
    pressureLevel=850,
)
print(f"West Africa 850 hPa grid: lat={wa.latitude.size}, lon={wa.longitude.size}")

# ============================================================
# DOWNLOAD AND SAVE ONE VARIABLE AT A TIME
# ============================================================
total, used, free = shutil.disk_usage(".")
print(f"Disk free: {free / 1e9:.1f} GB\n")

for v in vars_needed:
    out = f"era5_wa_{v}850_2003_2025.nc"

    if os.path.exists(out):
        print(f"[SKIP] {out} already exists ({os.path.getsize(out)/1e9:.2f} GB)")
        continue

    print(f"[START] {v}850")
    sub = wa[v].sel(time=slice("2003-01-01", "2025-12-31"))
    # Keep 6-hourly steps: 00, 06, 12, 18 UTC
    sub = sub.isel(time=(sub.time.dt.hour % 6 == 0))

    success = False
    for attempt in range(1, 4):
        try:
            sub.load()
            sub.to_netcdf(out)
            size_gb = os.path.getsize(out) / 1e9
            print(f"[DONE] {v}850 -> {out} ({size_gb:.2f} GB)")
            success = True
            break
        except Exception as e:
            print(f"[RETRY {attempt}/3] {v}850 failed: {e}")
            time.sleep(15)

    if not success:
        print(f"[FAIL] {v}850 could not be downloaded. Re-run the script to retry.")

print("\nPressure-level download complete.")
print("Files:")
for f in sorted(os.listdir(".")):
    if f.startswith("era5_wa_") and "850" in f and f.endswith(".nc"):
        print(f"  {f}: {os.path.getsize(f)/1e9:.2f} GB")
