import xarray as xr
import glob

files = sorted(glob.glob("cams_aod_wa_*.nc"))
print(f"Found {len(files)} CAMS files:")
for f in files:
    print(" ", f)

ds = xr.open_mfdataset(files, combine="by_coords")
print("\n=== Merged dataset ===")
print(ds)
print("\nVars:", list(ds.data_vars))
print("Coords:", list(ds.coords))

ds.to_netcdf("cams_aod_wa_2003_2025.nc")
print("\nSaved cams_aod_wa_2003_2025.nc")
