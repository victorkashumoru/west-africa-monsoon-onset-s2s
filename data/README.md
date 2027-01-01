# Data

This folder contains placeholders only. The processed datasets and model tensors are hosted on Zenodo at https://doi.org/10.5281/zenodo.25869306.

## Data Sources

- CHIRPS v2.0 daily precipitation: https://data.chc.ucsb.edu/products/CHIRPS-2.0/
- CAMS EAC4 aerosol reanalysis: https://ads.atmosphere.copernicus.eu/
- ERA5 meteorological reanalysis (ARCO geo-chunked archive): https://arco.datastores.ecmwf.int/

## Processed Data Files (on Zenodo)

The Zenodo record contains `monsoon_onset_data.zip`, which includes:

- `unified_west_africa_2003_2025_cropped.nc` — unified daily predictor dataset (15 variables, 0.25° and 0.5°)
- `onset_labels_025deg_wmo.npy` — onset day labels at 0.25°
- `onset_labels_05deg_wmo.npy` — onset day labels at 0.5°
- `model_inputs_may1.npy` — input tensors (30-day April window, 0.25°)
- `model_inputs_may1_05deg.npy` — input tensors (30-day April window, 0.5°)
- `model_targets_may1.npy`, `model_targets_may1_05deg.npy` — onset anomaly targets
- `model_masks_may1.npy`, `model_masks_may1_05deg.npy` — valid cell masks
- `model_years_may1.npy`, `model_years_may1_05deg.npy` — year arrays
- `lat_05deg.npy`, `lon_05deg.npy`, `lat_restricted.npy`, `lon_restricted.npy` — grid coordinates
- `test_predictions.npy`, `test_targets.npy`, `test_masks.npy`, `test_years.npy` — test evaluation outputs
- `convlstm_best.pt` — trained ConvLSTM checkpoint

To reproduce the data pipeline, run the scripts in `../code/data_pipeline/`.
