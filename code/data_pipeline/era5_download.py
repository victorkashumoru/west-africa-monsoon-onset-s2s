import os
import time
import shutil
import datetime
import xarray as xr
from obstore.store import HTTPStore
from zarr.storage import ObjectStore

# ============================================================
# CONFIGURATION — replace with your real CDS API key
# ============================================================
cdsapi_key = "0bb8943e-5489-4b55-b45a-b6ec22f4d2aa"

url = "https://arco.datastores.ecmwf.int/cadl-arco-geo-002/arco/reanalysis_era5_single_levels/sfc/geoChunked.zarr"

vars_needed = ["tp", "u10", "v10", "t2m", "d2m", "msl", "blh"]

# ============================================================
# OPEN DATASET — follow ECMWF official obstore example exactly
# ============================================================
print("Opening ARCO ERA5 single-levels Zarr with obstore...")

http_store = HTTPStore(
    url,
    client_options={
        "default_headers": {"Authorization": f"Bearer {cdsapi_key}"},
    },
)
store = ObjectStore(http_store, read_only=True)
ds = xr.open_zarr(store)

print("Latitude ascending?", ds.latitude.values[0] < ds.latitude.values[-1])
print("Longitude ascending?", ds.longitude.values[0] < ds.longitude.values[-1])

# Subset West Africa: lat 4-20, lon -20 to 20
wa = ds.sel(latitude=slice(4, 20), longitude=slice(-20, 20))
print(f"West Africa grid: lat={wa.latitude.size}, lon={wa.longitude.size}\n")

# ============================================================
# DOWNLOAD AND SAVE ONE VARIABLE AT A TIME
# ============================================================
total, used, free = shutil.disk_usage(".")
print(f"Disk free: {free / 1e9:.1f} GB\n")

for v in vars_needed:
    out = f"era5_wa_{v}_2003_2025.nc"

    if os.path.exists(out):
        print(f"[SKIP] {out} already exists ({os.path.getsize(out)/1e9:.2f} GB)")
        continue

    print(f"[START] {v}")
    sub = wa[v].sel(time=slice("2003-01-01", "2025-12-31"))
    # Keep 6-hourly steps: 00, 06, 12, 18 UTC
    sub = sub.isel(time=(sub.time.dt.hour % 6 == 0))

    success = False
    for attempt in range(1, 4):
        try:
            sub.load()
            sub.to_netcdf(out)
            size_gb = os.path.getsize(out) / 1e9
            print(f"[DONE] {v} -> {out} ({size_gb:.2f} GB)")
            success = True
            break
        except Exception as e:
            print(f"[RETRY {attempt}/3] {v} failed: {e}")
            time.sleep(15)

    if not success:
        print(f"[FAIL] {v} could not be downloaded. Re-run the script to retry.")

print("\nAll variables processed.")
print("Files in current directory:")
for f in sorted(os.listdir(".")):
    if f.startswith("era5_wa_") and f.endswith(".nc"):
        print(f"  {f}: {os.path.getsize(f)/1e9:.2f} GB")
