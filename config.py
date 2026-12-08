"""Shared settings for the SMARD forecasting pipeline. Every script imports from here."""
from pathlib import Path

# ---- files ---------------------------------------------------------------------------------
DATA = Path("data")
RAW = DATA / "smard_hourly_raw.csv"          # written by 01_collect_smard.py
CLEAN = DATA / "smard_hourly_clean.csv"      # written by 02_clean.py
FEATURES = DATA / "features.pkl"             # written by 04_features.py
PREDICTIONS = DATA / "predictions.pkl"       # written by 05_models.py
OUT = Path("outputs")
FIG = OUT / "figures"
TAB = OUT / "tables"

# ---- time ----------------------------------------------------------------------------------
# Days are defined in fixed Central European Time (UTC+1, no daylight saving) so that every
# day has exactly 24 hours. A daylight-saving flag is given to the models as a feature.
UTC_OFFSET_H = 1
ISSUE_HOUR = 10          # forecasts for day D are issued at 10:00 on day D-1
N_MORNING = ISSUE_HOUR   # hours 00..09 of day D-1 are known at issue time

# ---- evaluation design ---------------------------------------------------------------------
TEST_DAYS = 365          # most recent year: never seen in training or tuning
CALIB_DAYS = 365         # year before: used only to calibrate prediction intervals
QUANTILES = [0.05, 0.25, 0.50, 0.75, 0.95]
SEED = 0

# ---- physics -------------------------------------------------------------------------------
# Grid of points covering Germany, used to average the clear-sky irradiance
LATS = [48.0, 51.0, 54.0]
LONS = [7.5, 10.5, 13.5]
ENVELOPE_DAYS = 45       # look-back window of the solar capacity envelope
ENVELOPE_Q = 0.98        # quantile of (generation / clear-sky irradiance) taken as capacity
CEIL_MARGIN = 1.15       # safety margin on the physical ceiling
CEIL_DIFFUSE = 0.01      # small allowance for diffuse light at very low sun

# ---- storage example (07_optimise.py) --------------------------------------------------------
BATT_POWER_MW = 5_000    # hypothetical storage fleet: 5 GW
BATT_ENERGY_MWH = 20_000 # 20 GWh
BATT_EFF = 0.95          # one-way efficiency (about 0.90 round trip)

TARGETS = {"load": "load_mwh", "solar": "solar_mwh"}
