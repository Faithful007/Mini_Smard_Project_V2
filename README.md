# Physics-informed day-ahead forecasting of German load and solar generation (SMARD data)

A small, reproducible pipeline: data collection, cleaning, exploratory analysis, feature
engineering, machine-learning and deep-learning forecasts with uncertainty, and a storage
scheduling example that measures what the forecasts are worth for a decision.

Data: Bundesnetzagentur | SMARD.de, licence CC BY 4.0.

## Run

    pip install -r requirements.txt
    python run_all.py                  # downloads the data, then runs every step
    python run_all.py --skip-download  # if data/smard_hourly_raw.csv already exists

| Step | Script | What it does | Main outputs |
|---|---|---|---|
| 1 | `01_collect_smard.py` | Downloads hourly series from SMARD | `data/smard_hourly_raw.csv` |
| 2 | `02_clean.py` | Cleaning rules and data-quality report | `data/smard_hourly_clean.csv`, `outputs/tables/data_quality.*` |
| 3 | `03_eda.py` | Exploratory figures that motivate the model design | `outputs/figures/eda_*.png` |
| 4 | `04_features.py` | Features available at issue time; clear-sky physics; train/calibration/test split | `data/features.pkl` |
| 5 | `05_models.py` | Baselines, ridge, gradient boosting, GRU network, physics-constrained GRU | `data/predictions.pkl` |
| 6 | `06_evaluate.py` | Test-year accuracy, calibrated intervals, physical consistency | `outputs/tables/*.csv`, `outputs/figures/results_*.png` |
| 7 | `07_optimise.py` | Storage scheduling with each forecast (linear programme) | `outputs/tables/storage.csv` |

Settings shared by all steps are in `config.py`.

## Forecast setting

At 10:00 CET on day D-1 the models forecast the 24 hourly values of day D, using only
data available at that moment. The most recent 365 days are the test set; the 365 days
before are used only to calibrate prediction intervals; everything earlier is training data.

## Testing without a network connection

`python tests/make_fixture.py` writes a synthetic file with the same columns as the SMARD
download, so every step can be exercised offline. Its numbers are invented and are not results.
