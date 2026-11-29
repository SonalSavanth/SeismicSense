"""
loader.py — Agent 1: Data Loader
---------------------------------
Downloads the Apollo seismic event catalogs and location tables from NASA PDS,
merges them into a unified, clean DataFrame, and prints a summary.

NASA PDS (Planetary Data System) hosts the Apollo Passive Seismic Experiment
Expanded Event Catalog bundle at Washington University in St. Louis.
"""

import os
import sys
import pandas as pd
import requests

# Base URL for the NASA PDS Apollo Seismic Event Catalog data directory.
PDS_BASE = (
    "https://pds-geosciences.wustl.edu/lunar/"
    "urn-nasa-pds-apollo_seismic_event_catalog/data/"
)

# Key catalog tables:
# 1. levent.1008weber.csv: Master catalog (~13,000 events) containing timings, codes, amplitudes, grades.
# 2. nakamura_1979_sm_locations.csv: Precise lat/lon/magnitude for Shallow Moonquakes (HFT).
# 3. nakamura_2005_dm_locations.csv: Resolved lat/lon/depth coordinates for Deep Moonquake nests (A1, A2, ...).
# 4. nakamura_1983_ai_locations.csv: Ground-truth coordinates for artificial impacts (LM / S-IVB).
CATALOG_FILES = {
    "levent.1008weber.csv": PDS_BASE + "levent.1008weber.csv",
    "nakamura_1979_sm_locations.csv": PDS_BASE + "nakamura_1979_sm_locations.csv",
    "nakamura_2005_dm_locations.csv": PDS_BASE + "nakamura_2005_dm_locations.csv",
    "nakamura_1983_ai_locations.csv": PDS_BASE + "nakamura_1983_ai_locations.csv",
}

DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "catalogs")
OUT_FILE = os.path.join(DATA_DIR, "events_raw.csv")


def download_file(url: str, dest: str) -> None:
    """Download a file with caching: skip if already present locally."""
    if os.path.exists(dest) and os.path.getsize(dest) > 0:
        print(f"  [cache] {os.path.basename(dest)} already on disk — skipping.")
        return

    print(f"  [GET]   {url}")
    response = requests.get(url, stream=True, timeout=60)
    response.raise_for_status()

    with open(dest, "wb") as f:
        for chunk in response.iter_content(chunk_size=65536):
            f.write(chunk)

    size_kb = os.path.getsize(dest) / 1024
    print(f"  [saved] {os.path.basename(dest)} ({size_kb:.1f} KB)")


def parse_master_weber(path: str) -> pd.DataFrame:
    """
    Parse levent.1008weber.csv.
    T1 / T2 codes:
      A = Deep Moonquake (nest in N1 / N2)
      H = Shallow Moonquake (High-Frequency Teleseismic)
      M / C = Meteoroid Impact
      L = Lunar Module ascent stage impact (Artificial)
      S = Saturn S-IVB booster impact (Artificial)
      T = Thermal moonquake
      Z / X = Unclassified / noise
    """
    df = pd.read_csv(path, low_memory=False)

    # 1. Determine primary event type
    # Prefer T2 (updated classification) over T1 when available
    type_code = df["T2"].fillna(df["T1"]).fillna("Z").str.upper().str.strip()

    type_map = {
        "A": "deep_MQ",
        "H": "shallow_MQ",
        "M": "meteoroid",
        "C": "meteoroid",
        "L": "artificial",
        "S": "artificial",
        "T": "thermal",
    }
    df["event_type"] = type_code.map(lambda c: type_map.get(c, "unclassified"))

    # 2. Extract Nest ID for deep moonquakes (from N2 or N1)
    nest_series = df["N2"].fillna(df["N1"])
    # Format nest as integer string or 'A' + number
    df["nest"] = nest_series.apply(
        lambda n: f"A{int(n)}" if pd.notna(n) and str(n).replace('.','').isdigit() and float(n) > 0 else None
    )

    # 3. Absolute timestamp construction
    # Y is 2-digit year (69-77) -> 1900 + Y
    # JD is Julian Day (Day of Year 1-366)
    # S is HHMM (e.g. 2348 -> 23:48, or 9 -> 00:09)
    df["year"] = df["Y"].apply(lambda y: 1900 + int(y) if pd.notna(y) else 1970)
    df["day_of_year"] = df["JD"].fillna(1).astype(int)

    def parse_hhmm(s_val):
        if pd.isna(s_val):
            return 0, 0
        s_int = int(s_val)
        hh = s_int // 100
        mm = s_int % 100
        return min(23, max(0, hh)), min(59, max(0, mm))

    time_tuples = df["S"].apply(parse_hhmm)
    df["hour"] = [t[0] for t in time_tuples]
    df["minute"] = [t[1] for t in time_tuples]
    df["second"] = 0

    dt_str = (
        df["year"].astype(str) + "-" +
        df["day_of_year"].astype(str).str.zfill(3) + "T" +
        df["hour"].astype(str).str.zfill(2) + ":" +
        df["minute"].astype(str).str.zfill(2) + ":00"
    )
    df["time_abs"] = pd.to_datetime(dt_str, format="%Y-%jT%H:%M:%S", errors="coerce")

    # 4. Amplitude proxy: peak across station channels A1, A2, A3, A4
    for col in ["A1", "A2", "A3", "A4"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df["amplitude"] = df[["A1", "A2", "A3", "A4"]].max(axis=1)

    # 5. Station detection count
    trace_cols = [c for c in df.columns if any(st in c for st in ["12", "14", "15", "16"])]
    df["n_stations"] = (df[trace_cols].notna() & (df[trace_cols] != "")).sum(axis=1)

    # 6. Quality grade
    df["quality"] = df["Grade"].fillna("C").str.strip()

    # Base coordinates (will be updated from specialized location tables)
    df["lat"] = float("nan")
    df["lon"] = float("nan")
    df["depth_km"] = float("nan")
    df["magnitude"] = float("nan")

    return df


def attach_locations(df: pd.DataFrame, data_dir: str) -> pd.DataFrame:
    """
    Enrich events with coordinates:
    - Deep moonquakes get lat/lon/depth from Nakamura 2005 nest table.
    - Shallow moonquakes get lat/lon/mag from Nakamura 1979 table.
    - Artificial impacts get lat/lon from Nakamura 1983 table.
    """
    # 1. Nakamura 2005 DM locations (by Nest)
    dm_path = os.path.join(data_dir, "nakamura_2005_dm_locations.csv")
    if os.path.exists(dm_path):
        dm_loc = pd.read_csv(dm_path)
        # DM table has columns: A (nest number), Lat, Long, Depth
        dm_loc["nest_key"] = "A" + dm_loc["A"].astype(str)
        nest_to_lat = dict(zip(dm_loc["nest_key"], dm_loc["Lat"]))
        nest_to_lon = dict(zip(dm_loc["nest_key"], dm_loc["Long"]))
        nest_to_depth = dict(zip(dm_loc["nest_key"], dm_loc["Depth"]))

        dm_mask = (df["event_type"] == "deep_MQ") & df["nest"].notna()
        df.loc[dm_mask, "lat"] = df.loc[dm_mask, "nest"].map(nest_to_lat)
        df.loc[dm_mask, "lon"] = df.loc[dm_mask, "nest"].map(nest_to_lon)
        df.loc[dm_mask, "depth_km"] = df.loc[dm_mask, "nest"].map(nest_to_depth)

    # 2. Nakamura 1979 SM locations (by Year, Day)
    sm_path = os.path.join(data_dir, "nakamura_1979_sm_locations.csv")
    if os.path.exists(sm_path):
        sm_loc = pd.read_csv(sm_path)
        sm_loc["match_key"] = sm_loc["Year"].astype(str) + "_" + sm_loc["Day"].astype(str)
        sm_dict = sm_loc.set_index("match_key")[["Lat", "Long", "Magnitude"]].to_dict(orient="index")

        for idx, row in df[df["event_type"] == "shallow_MQ"].iterrows():
            key = f"{row['year']}_{row['day_of_year']}"
            if key in sm_dict:
                df.at[idx, "lat"] = sm_dict[key]["Lat"]
                df.at[idx, "lon"] = sm_dict[key]["Long"]
                df.at[idx, "magnitude"] = sm_dict[key]["Magnitude"]
                df.at[idx, "depth_km"] = 20.0  # Shallow moonquakes are crustal (~20-30 km)

    # 3. Nakamura 1983 Artificial Impact locations
    ai_path = os.path.join(data_dir, "nakamura_1983_ai_locations.csv")
    if os.path.exists(ai_path):
        ai_loc = pd.read_csv(ai_path)
        ai_loc["year_full"] = 1900 + ai_loc["Y"]
        ai_loc["match_key"] = ai_loc["year_full"].astype(str) + "_" + ai_loc["JD"].astype(str)
        ai_dict = ai_loc.set_index("match_key")[["Lat", "Long"]].to_dict(orient="index")

        for idx, row in df[df["event_type"] == "artificial"].iterrows():
            key = f"{row['year']}_{row['day_of_year']}"
            if key in ai_dict:
                df.at[idx, "lat"] = ai_dict[key]["Lat"]
                df.at[idx, "lon"] = ai_dict[key]["Long"]
                df.at[idx, "depth_km"] = 0.0  # Surface impact

    return df


def run(data_dir: str = DATA_DIR, out_file: str = OUT_FILE) -> pd.DataFrame:
    """Download catalog files, parse master records, attach coordinates, and save output."""
    os.makedirs(data_dir, exist_ok=True)

    print("\n[Loader] Downloading catalog files from NASA PDS...")
    for filename, url in CATALOG_FILES.items():
        dest = os.path.join(data_dir, filename)
        download_file(url, dest)

    master_path = os.path.join(data_dir, "levent.1008weber.csv")
    if not os.path.exists(master_path):
        sys.exit(f"[Loader] ERROR: Master catalog {master_path} missing!")

    print("\n[Loader] Parsing master Weber catalog...")
    df = parse_master_weber(master_path)

    print("[Loader] Enriching events with coordinates from location tables...")
    df = attach_locations(df, data_dir)

    # Filter to main columns of interest
    cols_to_keep = [
        "time_abs", "year", "day_of_year", "hour", "minute",
        "event_type", "nest", "quality", "amplitude", "n_stations",
        "lat", "lon", "depth_km", "magnitude"
    ]
    df = df[cols_to_keep]

    df.to_csv(out_file, index=False)
    print(f"\n[Loader] ✓ Clean raw catalog saved → {out_file}")
    print(f"         Total records : {len(df)}")
    print("\n  Event type breakdown:")
    for etype, cnt in df["event_type"].value_counts().items():
        print(f"    {etype:<15} : {cnt:>5}")

    loc_cnt = (df["lat"].notna() & df["lon"].notna()).sum()
    print(f"\n  Events with coordinates (Lat/Lon) : {loc_cnt} / {len(df)}")
    print(f"  Date range: {df['time_abs'].min()} to {df['time_abs'].max()}")

    return df


if __name__ == "__main__":
    run()
