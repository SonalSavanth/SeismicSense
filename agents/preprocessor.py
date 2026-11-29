"""
preprocessor.py — Agent 2: Feature Preparation & Leak-Free Splitting
--------------------------------------------------------------------
Prepares leakage-free features and creates a nest-grouped train/test split.

Jargon glossary:
- Data leakage: When a model trains on information that will not exist at test time
  (e.g., coordinates, depth, or specific calendar dates that memorise unique historical events).
- Stratification: Ensuring each set (train and test) gets a fair, proportional share of rare classes.
- Grouping: Keeping repeated events from the exact same physical origin (same moonquake nest)
  together in either train OR test, so the model learns patterns rather than memorising the nest.
"""

import json
import os
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data")
RAW_FILE = os.path.join(DATA_DIR, "catalogs", "events_raw.csv")
FEATURES_FILE = os.path.join(DATA_DIR, "events_features.csv")
UNCLASSIFIED_FEATURES_FILE = os.path.join(DATA_DIR, "events_unclassified_features.csv")
SPLITS_FILE = os.path.join(DATA_DIR, "splits.json")

TARGET_CLASSES = ["deep_MQ", "shallow_MQ", "meteoroid", "artificial"]


def build_clean_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Extract ONLY physical signal properties and tidal periodicity.
    Excludes coordinates, depth, nest ID, and day_of_year to prevent data leakage.
    """
    X = pd.DataFrame(index=df.index)

    # 1. Amplitude (clipped at 0 to clean -1 flags, then log1p-transformed)
    # In historical PDS data, -1 denotes missing or uncalibrated amplitude.
    clean_amp = df["amplitude"].clip(lower=0).fillna(0)
    X["log_amplitude"] = np.log1p(clean_amp)

    # 2. Number of station components registering shaking (spatial spread)
    X["n_stations"] = df["n_stations"].fillna(1).astype(float)

    # 3. Quality score (convert categorical Grade A/B/C to integer 3/2/1)
    quality_map = {"A": 3, "B": 2, "C": 1, "D": 0}
    X["quality_score"] = df["quality"].map(lambda q: quality_map.get(str(q).strip().upper(), 1))

    # 4. Tidal cycle proxy (27.3-day lunar synodic/sidereal orbital period)
    # Deep moonquakes follow lunar orbital stress patterns; encoded as smooth continuous cycles
    tidal_phase = 2 * np.pi * (df["day_of_year"] % 27.3) / 27.3
    X["tidal_sin"] = np.sin(tidal_phase)
    X["tidal_cos"] = np.cos(tidal_phase)

    # 5. Diurnal cycle proxy (24-hour hour-of-day)
    # Encodes daytime/nighttime thermal variations
    hour_phase = 2 * np.pi * df["hour"] / 24.0
    X["hour_sin"] = np.sin(hour_phase)
    X["hour_cos"] = np.cos(hour_phase)

    return X


def make_leak_free_split(df: pd.DataFrame, seed: int = 42) -> tuple[list[int], list[int]]:
    """
    Split data into 80% train and 20% test:
    - Deep moonquakes with a nest ID stay grouped together (nest is never split across train/test).
    - Events with no nest (shallow, meteoroid, artificial) are treated as individual unique groups.
    - Uses StratifiedGroupKFold to guarantee representation of rare classes in both sets.
    """
    # Build unique group identifier: keep nests together; give unique group IDs to non-nest events
    groups = df["nest"].copy()
    no_nest = groups.isna()
    groups[no_nest] = [f"single_event_{i}" for i in range(no_nest.sum())]

    # StratifiedGroupKFold balances rare classes while strictly respecting nest boundaries
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    train_idx, test_idx = next(sgkf.split(df, y=df["event_type"], groups=groups))

    return train_idx.tolist(), test_idx.tolist()


def run(raw_file: str = RAW_FILE) -> tuple[pd.DataFrame, dict]:
    """Load raw catalog, build leak-free feature table, compute split, and save artifacts."""
    print("\n[Preprocessor] Reading raw Apollo events...")
    raw_df = pd.read_csv(raw_file)

    # Filter to only the 4 target classes (discarding unclassified noise and thermal quakes)
    df = raw_df[raw_df["event_type"].isin(TARGET_CLASSES)].copy().reset_index(drop=True)
    print(f"  Total target events: {len(df)}")

    # Step 1: Engineer features without leakage
    print("[Preprocessor] Computing leakage-free features (amplitude, n_stations, quality, tidal & hour cycle)...")
    X = build_clean_features(df)

    # Preserve metadata (lat, lon, depth, nest, time) purely for mapping and evaluation
    metadata_cols = ["time_abs", "event_type", "nest", "lat", "lon", "depth_km"]
    feature_df = pd.concat([df[metadata_cols], X], axis=1)
    feature_df.to_csv(FEATURES_FILE, index=False)
    print(f"  ✓ Saved features file → {FEATURES_FILE}")

    # Also build features for the 'unclassified' events so the trained model can label them later
    unclass_df = raw_df[raw_df["event_type"] == "unclassified"].copy().reset_index(drop=True)
    if not unclass_df.empty:
        X_unclass = build_clean_features(unclass_df)
        unclass_feat_df = pd.concat([unclass_df[metadata_cols], X_unclass], axis=1)
        unclass_feat_df.to_csv(UNCLASSIFIED_FEATURES_FILE, index=False)
        print(f"  ✓ Saved unclassified features ({len(unclass_feat_df)} events) → {UNCLASSIFIED_FEATURES_FILE}")

    # Step 2: Stratified Group Split
    print("[Preprocessor] Generating Stratified Group Train/Test split...")
    train_idx, test_idx = make_leak_free_split(df)

    split_info = {
        "train_indices": train_idx,
        "test_indices": test_idx,
        "feature_cols": list(X.columns),
        "target_classes": TARGET_CLASSES,
        "n_train": len(train_idx),
        "n_test": len(test_idx),
    }

    with open(SPLITS_FILE, "w") as f:
        json.dump(split_info, f, indent=2)
    print(f"  ✓ Saved split metadata → {SPLITS_FILE}")

    # Step 3: Print diagnostic summary of train and test balance
    train_y = df.loc[train_idx, "event_type"]
    test_y = df.loc[test_idx, "event_type"]

    print("\n  Class distribution across train and test sets:")
    print(f"  {'Class':<15} | {'Train (80%)':<12} | {'Test (20%)':<12}")
    print("  " + "-" * 45)
    for c in TARGET_CLASSES:
        print(f"  {c:<15} | {train_y.value_counts().get(c, 0):<12} | {test_y.value_counts().get(c, 0):<12}")

    return feature_df, split_info


if __name__ == "__main__":
    run()
