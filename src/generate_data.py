"""
===========================================================================
  EARTHQUAKE PREDICTION WITH MACHINE LEARNING
  Data Generator Script

  KKR Gen AI Innovations | https://kkrgenaiinnovations.com
  Email: info@kkrgenaiinnovations.com | WhatsApp: +1 470-861-6312
===========================================================================

PURPOSE:
  Generates a realistic synthetic earthquake dataset for training and testing
  the ML model. The dataset simulates real-world seismic readings from
  major earthquake-prone regions around the world.

HOW TO RUN:
  python src/generate_data.py
"""

import numpy as np
import pandas as pd
import os

# Seed for reproducibility
np.random.seed(42)

# -------------------------------------------------------------------
# CONFIG
# -------------------------------------------------------------------
NUM_SAMPLES = 5000
OUTPUT_PATH = os.path.join("data", "raw", "earthquake_data.csv")

# Major seismically active regions (lat_range, lon_range, name)
REGIONS = [
    (-55.0, 70.0,  -180.0, 180.0, "Pacific Ring of Fire"),
    (30.0,  45.0,   25.0,   55.0, "Middle East"),
    (35.0,  45.0,  130.0,  145.0, "Japan"),
    (-10.0, 10.0,   95.0,  120.0, "Indonesia"),
    (30.0,  45.0,   60.0,   80.0, "Himalayas"),
    (36.0,  42.0,  -122.0, -115.0, "California (USA)"),
    (-35.0,-15.0,  -75.0,  -65.0, "Chile"),
    (37.0,  42.0,   27.0,   45.0, "Turkey"),
]


def generate_earthquake_dataset(n_samples: int = NUM_SAMPLES) -> pd.DataFrame:
    """
    Generates a synthetic but realistic earthquake dataset.

    Features created:
      - latitude, longitude  : Geographic coordinates
      - depth_km             : Focal depth (km) — deeper quakes feel weaker at surface
      - prev_magnitude       : Magnitude of the previous quake in the area (sequence signal)
      - seismic_gap_days     : Days since last significant quake in the region
      - fault_distance_km    : Distance from nearest known fault line (km)
      - plate_boundary       : 1 = on plate boundary, 0 = intraplate
      - soil_type            : 0=Rock, 1=Stiff Soil, 2=Soft Soil (amplification factor)
      - station_count        : Number of seismic stations that recorded the event
      - p_wave_velocity      : Primary wave velocity (km/s) — indicator of rock density
      - s_wave_velocity      : Secondary wave velocity (km/s)
      - stress_drop_bar      : Stress drop in bars — energy released per unit area
      - b_value              : Gutenberg-Richter b-value of the region
      - magnitude (TARGET)   : Richter magnitude we want to predict
      - alert_level (TARGET) : Green / Yellow / Orange / Red alert category
    """

    rows = []
    for _ in range(n_samples):
        # Pick a random region
        region = REGIONS[np.random.randint(0, len(REGIONS))]
        lat = np.random.uniform(region[0], region[1])
        lon = np.random.uniform(region[2], region[3])

        # Focal depth: shallow (0-70 km), intermediate (70-300 km), deep (300-700 km)
        depth_category = np.random.choice([0, 1, 2], p=[0.70, 0.20, 0.10])
        if depth_category == 0:
            depth_km = np.random.uniform(0, 70)
        elif depth_category == 1:
            depth_km = np.random.uniform(70, 300)
        else:
            depth_km = np.random.uniform(300, 700)

        fault_distance_km  = np.random.exponential(scale=30)      # mostly near faults
        plate_boundary     = 1 if fault_distance_km < 20 else 0
        prev_magnitude     = np.random.uniform(1.0, 7.0)
        seismic_gap_days   = np.random.exponential(scale=180)      # avg 6 months gap
        soil_type          = np.random.choice([0, 1, 2], p=[0.5, 0.3, 0.2])
        station_count      = np.random.randint(3, 50)
        p_wave_velocity    = np.random.uniform(5.5, 8.5)
        s_wave_velocity    = p_wave_velocity / np.random.uniform(1.6, 1.85)  # Vp/Vs ratio
        stress_drop_bar    = np.random.uniform(10, 300)
        b_value            = np.random.uniform(0.6, 1.4)

        # ---------------------------------------------------------------
        # Magnitude formula (physics-inspired, not purely random)
        # Deeper quakes tend to be smaller at surface; fault proximity
        # and stress drop increase magnitude.
        # ---------------------------------------------------------------
        base_mag = (
            0.008 * stress_drop_bar
            + 0.3  * prev_magnitude
            - 0.003 * depth_km
            + 0.5  * plate_boundary
            - 0.4  * b_value
            + 0.02 * p_wave_velocity
            + np.random.normal(0, 0.6)   # natural variance
        )
        magnitude = float(np.clip(base_mag, 1.0, 9.5))

        # Alert level based on magnitude thresholds (USGS-style)
        if magnitude < 4.0:
            alert_level = "Green"
        elif magnitude < 5.5:
            alert_level = "Yellow"
        elif magnitude < 7.0:
            alert_level = "Orange"
        else:
            alert_level = "Red"

        rows.append({
            "latitude":           round(lat, 4),
            "longitude":          round(lon, 4),
            "depth_km":           round(depth_km, 2),
            "prev_magnitude":     round(prev_magnitude, 2),
            "seismic_gap_days":   round(seismic_gap_days, 1),
            "fault_distance_km":  round(fault_distance_km, 2),
            "plate_boundary":     plate_boundary,
            "soil_type":          soil_type,
            "station_count":      station_count,
            "p_wave_velocity":    round(p_wave_velocity, 3),
            "s_wave_velocity":    round(s_wave_velocity, 3),
            "stress_drop_bar":    round(stress_drop_bar, 2),
            "b_value":            round(b_value, 3),
            "magnitude":          round(magnitude, 2),
            "alert_level":        alert_level,
        })

    df = pd.DataFrame(rows)
    return df


def main():
    print("=" * 60)
    print("  KKR Gen AI Innovations — Earthquake Data Generator")
    print("=" * 60)
    print(f"\nGenerating {NUM_SAMPLES} synthetic earthquake records...")

    df = generate_earthquake_dataset(NUM_SAMPLES)

    os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)
    df.to_csv(OUTPUT_PATH, index=False)

    print(f"\nDataset saved to: {OUTPUT_PATH}")
    print(f"Shape           : {df.shape[0]} rows × {df.shape[1]} columns")
    print(f"\nMagnitude Distribution:")
    print(f"  Min : {df['magnitude'].min():.2f}")
    print(f"  Max : {df['magnitude'].max():.2f}")
    print(f"  Mean: {df['magnitude'].mean():.2f}")
    print(f"\nAlert Level Counts:")
    print(df["alert_level"].value_counts().to_string())
    print(f"\nFirst 5 rows preview:")
    print(df.head().to_string(index=False))
    print("\nData generation complete!")


if __name__ == "__main__":
    main()
