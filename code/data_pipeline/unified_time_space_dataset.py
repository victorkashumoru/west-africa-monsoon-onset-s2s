
import rioxarray as rxr
import xarray as xr
import pandas as pd
import numpy as np
import glob, os

all_tifs = sorted(glob.glob("chirps_extracted/*/*.tif"))
print(f"Total tif files: {len(all_tifs)}")

def parse_date(path):
    base = os.path.basename(path).replace(".tif", "")
    # base is like "20030101"
    return pd.Timestamp(f"{base[:4]}-{base[4:6]}-{base[6:8]}")

# Read first file to get spatial template
template = rxr.open_rasterio(all_tifs[0]).squeeze()
lat = template.y.values
lon = template.x.values

# Preallocate array: (time, lat, lon)
data = []
dates = []
for i, f in enumerate(all_tifs):
    arr = rxr.open_rasterio(f).squeeze().values
    data.append(arr)
    dates.append(parse_date(f))
    if i % 500 == 0:
        print(f"  Processed {i}/{len(all_tifs)}")

data = np.stack(data, axis=0)
ds = xr.Dataset(
    {"precip": (("time", "lat", "lon"), data)},
    coords={"time": pd.DatetimeIndex(dates), "lat": lat, "lon": lon}
)
ds["precip"].attrs["units"] = "mm/day"
ds.to_netcdf("chirps_wa_2003_2025.nc")
print("Saved chirps_wa_2003_2025.nc")
