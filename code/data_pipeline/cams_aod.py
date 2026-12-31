
import cdsapi

c = cdsapi.Client(
    url="https://ads.atmosphere.copernicus.eu/api",
    key="0bb8943e-5489-4b55-b45a-b6ec22f4d2aa"
)

for year in range(2003, 2026):
    print(f"Downloading CAMS EAC4 for {year}...")
    c.retrieve(
        "cams-global-reanalysis-eac4",
        {
            "variable": [
                "total_aerosol_optical_depth_550nm",
                "dust_aerosol_optical_depth_550nm",
                "organic_matter_aerosol_optical_depth_550nm",
            ],
            "date": f"{year}-01-01/{year}-12-31",
            "time": ["00:00", "03:00", "06:00", "09:00", "12:00", "15:00", "18:00", "21:00"],
            "area": [20, -20, 4, 20],
            "format": "netcdf",
        },
        f"cams_aod_wa_{year}.nc"
    )
    print(f"  Saved cams_aod_wa_{year}.nc")
