#!/usr/bin/env python3
"""
Step 1 of the pipeline: collect hourly German electricity data from SMARD.

Source   : Bundesnetzagentur | SMARD.de  (licence CC BY 4.0)
Endpoint : https://www.smard.de/app/chart_data/<filter>/<region>/...
           The same JSON files that feed the charts on smard.de. No account or key needed.
Output   : smard_hourly_raw.csv   one row per hour (UTC), one column per series, values in MWh
                                  per hour (price in EUR/MWh)
           smard_collection_log.json   what was requested, what arrived, when

Usage    : pip install requests pandas
           python 01_collect_smard.py                       # 2019-01-01 to today
           python 01_collect_smard.py --start 2021-01-01 --end 2025-12-31

The script keeps every downloaded weekly file in ./smard_cache/, so it can be stopped and
restarted without downloading anything twice.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import requests

BASE = "https://www.smard.de/app/chart_data"
RESOLUTION = "hour"

# column name -> (SMARD filter id, region)
SERIES = {
    # consumption
    "load_mwh":                (410,  "DE"),     # total grid load (Netzlast)
    "residual_load_mwh":       (4359, "DE"),     # load minus wind and solar, as published
    # actual generation
    "solar_mwh":               (4068, "DE"),
    "wind_onshore_mwh":        (4067, "DE"),
    "wind_offshore_mwh":       (1225, "DE"),
    "biomass_mwh":             (4066, "DE"),
    "hydro_mwh":               (1226, "DE"),
    "lignite_mwh":             (1223, "DE"),
    "hard_coal_mwh":           (4069, "DE"),
    "gas_mwh":                 (4071, "DE"),
    "nuclear_mwh":             (1224, "DE"),
    "pumped_storage_gen_mwh":  (4070, "DE"),
    # day-ahead forecasts published by the transmission system operators (benchmarks)
    "load_forecast_mwh":       (411,  "DE"),
    "solar_forecast_mwh":      (125,  "DE"),
    "wind_onshore_forecast_mwh":  (123,  "DE"),
    "wind_offshore_forecast_mwh": (3791, "DE"),
    # market
    "price_eur_mwh":           (4169, "DE-LU"),  # day-ahead price, bidding zone DE/LU
}

SESSION = requests.Session()
SESSION.headers["User-Agent"] = "smard-research-pipeline/1.0 (academic use)"


def get_json(url: str, cache_file: Path, retries: int = 4) -> dict | None:
    """Download one JSON file with retries; reuse the cached copy when present."""
    if cache_file.exists():
        return json.loads(cache_file.read_text())
    for attempt in range(retries):
        try:
            r = SESSION.get(url, timeout=30)
            if r.status_code == 404:
                return None
            r.raise_for_status()
            data = r.json()
            cache_file.parent.mkdir(parents=True, exist_ok=True)
            cache_file.write_text(json.dumps(data))
            return data
        except (requests.RequestException, ValueError):
            time.sleep(2 ** attempt)
    return None


def collect_series(name: str, filt: int, region: str, start_ms: int, end_ms: int,
                   cache: Path, workers: int) -> tuple[pd.Series, dict]:
    """Return one hourly series (UTC index) and a log entry."""
    folder = cache / f"{filt}_{region}"
    # the index file changes every week, so it is never read from the cache
    index_file = folder / "index.json"
    index_file.unlink(missing_ok=True)
    index = get_json(f"{BASE}/{filt}/{region}/index_{RESOLUTION}.json", index_file)
    log = {"filter": filt, "region": region, "files_requested": 0, "files_missing": 0, "rows": 0}
    if not index or "timestamps" not in index:
        log["error"] = "index not available"
        return pd.Series(dtype="float64", name=name), log

    week_ms = 7 * 24 * 3600 * 1000
    weeks = [t for t in index["timestamps"] if t + week_ms > start_ms and t <= end_ms]
    log["files_requested"] = len(weeks)
    newest = max(index["timestamps"])

    def fetch(ts: int):
        f = folder / f"{ts}.json"
        if ts >= newest - week_ms:        # the last two weeks are still being filled in
            f.unlink(missing_ok=True)
        return get_json(f"{BASE}/{filt}/{region}/{filt}_{region}_{RESOLUTION}_{ts}.json", f)

    rows: list[tuple[int, float | None]] = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for payload in pool.map(fetch, weeks):
            if payload is None or "series" not in payload:
                log["files_missing"] += 1
                continue
            rows.extend((t, v) for t, v in payload["series"])

    if not rows:
        log["error"] = "no data returned"
        return pd.Series(dtype="float64", name=name), log

    s = pd.DataFrame(rows, columns=["ms", name]).drop_duplicates("ms").set_index("ms")[name]
    s = s[(s.index >= start_ms) & (s.index <= end_ms)].sort_index()
    s.index = pd.to_datetime(s.index, unit="ms", utc=True)
    s.index.name = "timestamp_utc"
    log["rows"] = int(s.size)
    log["missing_values"] = int(s.isna().sum())
    return s.astype("float64"), log


def main() -> int:
    ap = argparse.ArgumentParser(description="Download hourly SMARD data for Germany.")
    ap.add_argument("--start", default="2019-01-01", help="first day, YYYY-MM-DD (UTC)")
    ap.add_argument("--end", default=None, help="last day, YYYY-MM-DD (UTC); default: today")
    ap.add_argument("--out", default="smard_hourly_raw.csv")
    ap.add_argument("--cache", default="smard_cache")
    ap.add_argument("--workers", type=int, default=6, help="parallel downloads per series")
    args = ap.parse_args()

    start = pd.Timestamp(args.start, tz="UTC")
    end = (pd.Timestamp(args.end, tz="UTC") + pd.Timedelta(hours=23)) if args.end \
        else pd.Timestamp.now(tz="UTC").floor("h")
    start_ms, end_ms = int(start.timestamp() * 1000), int(end.timestamp() * 1000)

    columns, log = [], {"source": "Bundesnetzagentur | SMARD.de (CC BY 4.0)",
                        "collected_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                        "start_utc": str(start), "end_utc": str(end), "series": {}}
    for name, (filt, region) in SERIES.items():
        t0 = time.time()
        s, entry = collect_series(name, filt, region, start_ms, end_ms, Path(args.cache), args.workers)
        log["series"][name] = entry
        status = entry.get("error", f"{entry['rows']} hours, {entry.get('missing_values', 0)} empty")
        print(f"{name:28s} filter {filt:<5d} {status}  ({time.time() - t0:.0f} s)", flush=True)
        if not s.empty:
            columns.append(s)

    if not columns:
        print("Nothing was downloaded. Check the internet connection and try again.", file=sys.stderr)
        return 1

    df = pd.concat(columns, axis=1).sort_index()
    # a complete hourly index makes any gap visible as an empty row
    df = df.reindex(pd.date_range(df.index.min(), df.index.max(), freq="h", tz="UTC", name="timestamp_utc"))
    df.to_csv(args.out, float_format="%.2f")
    Path("smard_collection_log.json").write_text(json.dumps(log, indent=2))
    print(f"\nSaved {args.out}: {len(df):,} hours x {df.shape[1]} series, "
          f"{df.index.min():%Y-%m-%d} to {df.index.max():%Y-%m-%d}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
