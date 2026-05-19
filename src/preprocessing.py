"""
===========================================================================
  EARTHQUAKE PREDICTION WITH MACHINE LEARNING
  Data Preprocessing Script

  KKR Gen AI Innovations | https://kkrgenaiinnovations.com
  Email: info@kkrgenaiinnovations.com | WhatsApp: +1 470-861-6312
===========================================================================

PURPOSE:
  Loads raw earthquake data, cleans it, engineers new features, scales
  numeric columns, and saves train/test splits ready for model training.

HOW TO RUN:
  python src/preprocessing.py
"""

import os
import pickle
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder


# -------------------------------------------------------------------
# PATHS
# -------------------------------------------------------------------
RAW_DATA_PATH       = os.path.join("data", "raw", "earthquake_data.csv")
PROCESSED_DIR       = os.path.join("data", "processed")
SCALER_PATH         = os.path.join("models", "scaler.pkl")
ENCODER_PATH        = os.path.join("models", "label_encoder.pkl")

FEATURE_COLS = [
    "latitude", "longitude", "depth_km", "prev_magnitude",
    "seismic_gap_days", "fault_distance_km", "plate_boundary",
    "soil_type", "station_count", "p_wave_velocity", "s_wave_velocity",
    "stress_drop_bar", "b_value",
    # Engineered features (added below)
    "depth_category", "log_fault_distance", "vp_vs_ratio",
    "energy_proxy", "gap_magnitude_interaction",
]

TARGET_REG   = "magnitude"         # regression target
TARGET_CLASS = "alert_level_enc"   # classification target (encoded)


def load_data(path: str = RAW_DATA_PATH) -> pd.DataFrame:
    print(f"[1] Loading data from: {path}")
    df = pd.read_csv(path)
    print(f"    Loaded {df.shape[0]} rows, {df.shape[1]} columns.")
    return df


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    print("[2] Cleaning data...")

    # Drop duplicates
    before = len(df)
    df = df.drop_duplicates()
    print(f"    Removed {before - len(df)} duplicate rows.")

    # Drop rows where magnitude is missing (target must exist)
    df = df.dropna(subset=["magnitude", "alert_level"])

    # Clip depth to valid seismic range
    df["depth_km"] = df["depth_km"].clip(0, 700)

    # Clip magnitude to valid Richter scale range
    df["magnitude"] = df["magnitude"].clip(1.0, 9.5)

    print(f"    Clean dataset: {df.shape[0]} rows remaining.")
    return df


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    print("[3] Engineering new features...")

    # Categorical depth: 0=Shallow, 1=Intermediate, 2=Deep
    df["depth_category"] = pd.cut(
        df["depth_km"],
        bins=[0, 70, 300, 700],
        labels=[0, 1, 2],
        include_lowest=True,
    ).astype(int)

    # Log-transform skewed feature to reduce outlier impact
    df["log_fault_distance"] = np.log1p(df["fault_distance_km"])

    # Vp/Vs ratio (rock type indicator)
    df["vp_vs_ratio"] = df["p_wave_velocity"] / df["s_wave_velocity"].replace(0, np.nan)
    df["vp_vs_ratio"] = df["vp_vs_ratio"].fillna(df["vp_vs_ratio"].median())

    # Energy proxy: seismic energy ∝ 10^(1.5 * magnitude)
    df["energy_proxy"] = 10 ** (1.5 * df["prev_magnitude"])

    # Interaction: long gap before a large previous quake → high stress buildup
    df["gap_magnitude_interaction"] = df["seismic_gap_days"] * df["prev_magnitude"]

    print(f"    New features added: depth_category, log_fault_distance, "
          f"vp_vs_ratio, energy_proxy, gap_magnitude_interaction")
    return df


def encode_target(df: pd.DataFrame) -> tuple[pd.DataFrame, LabelEncoder]:
    print("[4] Encoding alert level target...")
    le = LabelEncoder()
    # Ordered mapping: Green=0, Yellow=1, Orange=2, Red=3
    order = ["Green", "Yellow", "Orange", "Red"]
    le.fit(order)
    df[TARGET_CLASS] = le.transform(df["alert_level"])
    print(f"    Classes: {dict(zip(le.classes_, le.transform(le.classes_)))}")
    return df, le


def scale_features(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
) -> tuple[np.ndarray, np.ndarray, StandardScaler]:
    print("[5] Scaling features with StandardScaler...")
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled  = scaler.transform(X_test)
    print(f"    Feature mean (train): {X_train_scaled.mean():.4f}")
    print(f"    Feature std  (train): {X_train_scaled.std():.4f}")
    return X_train_scaled, X_test_scaled, scaler


def save_artifacts(scaler: StandardScaler, le: LabelEncoder):
    os.makedirs("models", exist_ok=True)
    with open(SCALER_PATH, "wb") as f:
        pickle.dump(scaler, f)
    with open(ENCODER_PATH, "wb") as f:
        pickle.dump(le, f)
    print(f"    Scaler saved  → {SCALER_PATH}")
    print(f"    Encoder saved → {ENCODER_PATH}")


def preprocess_pipeline(raw_path: str = RAW_DATA_PATH):
    print("=" * 60)
    print("  KKR Gen AI Innovations — Preprocessing Pipeline")
    print("=" * 60)

    df = load_data(raw_path)
    df = clean_data(df)
    df = engineer_features(df)
    df, le = encode_target(df)

    # Retain only columns that exist in FEATURE_COLS
    available_features = [c for c in FEATURE_COLS if c in df.columns]

    X = df[available_features]
    y_reg   = df[TARGET_REG]
    y_class = df[TARGET_CLASS]

    # 80/20 train-test split (stratified on alert level)
    X_train, X_test, yr_train, yr_test, yc_train, yc_test = train_test_split(
        X, y_reg, y_class,
        test_size=0.20,
        random_state=42,
        stratify=y_class,
    )

    X_train_sc, X_test_sc, scaler = scale_features(X_train, X_test)

    # Save processed splits
    os.makedirs(PROCESSED_DIR, exist_ok=True)
    np.save(os.path.join(PROCESSED_DIR, "X_train.npy"), X_train_sc)
    np.save(os.path.join(PROCESSED_DIR, "X_test.npy"),  X_test_sc)
    np.save(os.path.join(PROCESSED_DIR, "yr_train.npy"), yr_train.values)
    np.save(os.path.join(PROCESSED_DIR, "yr_test.npy"),  yr_test.values)
    np.save(os.path.join(PROCESSED_DIR, "yc_train.npy"), yc_train.values)
    np.save(os.path.join(PROCESSED_DIR, "yc_test.npy"),  yc_test.values)
    # Save feature names for later use
    pd.Series(available_features).to_csv(
        os.path.join(PROCESSED_DIR, "feature_names.csv"), index=False
    )

    save_artifacts(scaler, le)

    print(f"\nTrain size : {X_train_sc.shape[0]} samples")
    print(f"Test  size : {X_test_sc.shape[0]} samples")
    print(f"Features   : {X_train_sc.shape[1]}")
    print("\nPreprocessing complete!")

    return X_train_sc, X_test_sc, yr_train.values, yr_test.values, \
           yc_train.values, yc_test.values, scaler, le, available_features


if __name__ == "__main__":
    preprocess_pipeline()
