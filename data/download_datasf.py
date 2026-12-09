"""Download one year of DataSF medical calls into data/raw/ (gitignored).

Source: DataSF "Fire Department and Emergency Medical Services Dispatched Calls for Service"
(dataset nuek-vuh3, https://data.sf.gov/resource/nuek-vuh3). One row per dispatched unit.
Medical calls only (call_type_group "Potentially Life-Threatening" or "Non Life-threatening"), all unit types.

From the repo root:
    python -m data.download_datasf                 # 2025, writes data/raw/datasf_medical_2025.csv
    python -m data.download_datasf --year 2024
"""
import argparse
import json
import time
import urllib.parse
import urllib.request
from pathlib import Path

import pandas as pd

URL = "https://data.sf.gov/resource/nuek-vuh3.json"
RAW = Path(__file__).resolve().parent / "raw"
PAGE = 50_000
COLUMNS = [
    "call_number", "unit_id", "call_type", "call_type_group",
    "original_priority", "priority", "final_priority", "unit_type", "unit_sequence_in_call_dispatch",
    "received_dttm", "dispatch_dttm", "response_dttm", "on_scene_dttm",
    "transport_dttm", "hospital_dttm", "available_dttm",
    "call_final_disposition", "station_area", "case_location",
]
MEDICAL_GROUPS = ("Potentially Life-Threatening", "Non Life-threatening")


def _get(params, retries=4):
    url = URL + "?" + urllib.parse.urlencode(params)
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(url, timeout=300) as r:
                return json.load(r)
        except Exception:                      # retry with backoff
            if attempt == retries - 1:
                raise
            time.sleep(5 * (attempt + 1))


def download(year):
    groups = ",".join(f"'{g}'" for g in MEDICAL_GROUPS)
    where = (f"call_date >= '{year}-01-01' AND call_date < '{year + 1}-01-01' "
             f"AND call_type_group in ({groups})")
    rows, offset = [], 0
    while True:
        page = _get({"$select": ",".join(COLUMNS), "$where": where,
                     "$order": "call_number, unit_id", "$limit": PAGE, "$offset": offset})
        rows += page
        print(f"  {len(rows):,} rows")
        if len(page) < PAGE:
            break
        offset += PAGE
    df = pd.DataFrame(rows).reindex(columns=COLUMNS)
    # case_location is GeoJSON {"type": "Point", "coordinates": [lon, lat]}
    loc = df.pop("case_location")
    df["lon"] = loc.map(lambda p: p["coordinates"][0] if isinstance(p, dict) else None)
    df["lat"] = loc.map(lambda p: p["coordinates"][1] if isinstance(p, dict) else None)
    return df


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--year", type=int, default=2025)
    args = p.parse_args()
    RAW.mkdir(parents=True, exist_ok=True)
    out = RAW / f"datasf_medical_{args.year}.csv"
    print(f"Downloading {args.year} medical calls from {URL}")
    df = download(args.year)
    df.to_csv(out, index=False)
    print(f"Wrote {out} ({len(df):,} unit rows, {df['call_number'].nunique():,} calls)")


if __name__ == "__main__":
    main()
