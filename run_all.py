#!/usr/bin/env python3
"""Run the whole pipeline in order. Usage: python run_all.py [--skip-download]"""
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
STEPS = ["01_collect_smard.py", "02_clean.py", "03_eda.py", "04_features.py",
         "05_models.py", "06_evaluate.py", "07_optimise.py"]

if "--skip-download" in sys.argv:
    STEPS = STEPS[1:]
for step in STEPS:
    print(f"\n===== {step} =====", flush=True)
    args = ["--out", "data/smard_hourly_raw.csv"] if step.startswith("01") else []
    Path("data").mkdir(exist_ok=True)
    if subprocess.run([sys.executable, str(HERE / step), *args]).returncode != 0:
        sys.exit(f"{step} failed")
print("\nDone. Figures: outputs/figures   Tables and numbers: outputs/tables")
