# seismic-welllog-elastic-ml

Code for the paper:

> Kim et al. (2025), "Machine Learning-Based Prediction of Subsurface Elastic Properties Using Seismic and Well-Log Data", *IEEE Journal of Selected Topics in Applied Earth Observations and Remote Sensing*. [doi:10.1109/JSTARS.2025.3623096](https://doi.org/10.1109/JSTARS.2025.3623096)

The codes predict density, P-wave velocity, and S-wave velocity from seismic and well-log data with machine learning models, and estimate predictive uncertainty with Gaussian Process (GP) regression.

## Data

The codes use the public Volve field dataset (North Sea). The data are not redistributed here and can be obtained from the original source: [Equinor Volve data sharing](https://www.equinor.com/energy/volve-data-sharing).

File paths in the codes point to the authors' local folders and must be changed to your own paths.

## Code

### Preprocessing (`preprocessing/`)

Run in this order.

| File | Purpose |
| :--- | :--- |
| `01_interpolate_well_data.py` | Interpolate the well trajectory to a 1 m depth interval |
| `02_match_well_to_seismic.py` | Find the nearest seismic trace for each depth point of the well |
| `03_extract_seismic_window.py` | Extract the seismic traces and samples along the well path |
| `04_well_md_vd_interp.py` | Interpolate the well-log values onto the depths of the extracted seismic samples |

### Training (`training/`)

File names follow `<model>_<target>.py`. Each script is run on its own (`python gbt_density.py`). Paths and training settings (epochs, batch size, learning rate) are listed in section 1 at the top of each script.

| Model | Density | P-wave velocity | S-wave velocity |
| :--- | :--- | :--- | :--- |
| Gradient boosting trees (GBT) | `gbt_density.py` | `gbt_p-wave_velocity.py` | `gbt_s-wave_velocity.py` |
| LSTM | `lstm_density.py` | `lstm_p-wave_velocity.py` | `lstm_s-wave_velocity.py` |
| 1D-CNN | `1dcnn_density.py` | `1dcnn_p-wave_velocity.py` | `1dcnn_s-wave_velocity.py` |
| LSTM + GP | `lstm_gp_density.py` | `lstm_gp_p-wave_velocity.py` | `lstm_gp_s-wave_velocity.py` |
| 1D-CNN + GP | `1dcnn_gp_density.py` | `1dcnn_gp_p-wave_velocity.py` | `1dcnn_gp_s-wave_velocity.py` |

## Citation

If you use this code, please cite the paper above.
