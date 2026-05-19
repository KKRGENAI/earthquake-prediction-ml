"""
===========================================================================
  EARTHQUAKE PREDICTION WITH MACHINE LEARNING
  Prediction Script

  KKR Gen AI Innovations | https://kkrgenaiinnovations.com
  Email: info@kkrgenaiinnovations.com | WhatsApp: +1 470-861-6312
===========================================================================

PURPOSE:
  1. Batch prediction   — run the model on the full test set and save a CSV
  2. Single prediction  — enter one earthquake's features and get instant output
  3. Interactive demo   — guided prompts for students

HOW TO RUN:
  python src/predict.py                 # batch mode (default)
  python src/predict.py --interactive   # single/interactive mode
"""

import os
import sys
import pickle
import argparse
import numpy as np
import pandas as pd

# -------------------------------------------------------------------
# PATHS
# -------------------------------------------------------------------
PROCESSED_DIR    = os.path.join("data", "processed")
MODELS_DIR       = os.path.join("models")
OUTPUT_CSV       = os.path.join("outputs", "sample_outputs", "predictions.csv")
ALERT_LABELS     = ["Green", "Yellow", "Orange", "Red"]
ALERT_EMOJI      = {"Green": "✅", "Yellow": "⚠️", "Orange": "🟠", "Red": "🔴"}


def load_artifacts():
    """Load trained model, scaler, and label encoder."""
    with open(os.path.join(MODELS_DIR, "RandomForest_Regressor.pkl"), "rb") as f:
        reg_model = pickle.load(f)
    with open(os.path.join(MODELS_DIR, "RandomForest_Classifier.pkl"), "rb") as f:
        cls_model = pickle.load(f)
    with open(os.path.join(MODELS_DIR, "scaler.pkl"), "rb") as f:
        scaler = pickle.load(f)
    with open(os.path.join(MODELS_DIR, "label_encoder.pkl"), "rb") as f:
        le = pickle.load(f)
    features = pd.read_csv(
        os.path.join(PROCESSED_DIR, "feature_names.csv")
    )["0"].tolist()
    return reg_model, cls_model, scaler, le, features


def batch_predict():
    """Run predictions on the entire test set and save CSV."""
    print("=" * 65)
    print("  KKR Gen AI Innovations — Batch Prediction")
    print("=" * 65)

    reg_model, cls_model, scaler, le, features = load_artifacts()

    X_test   = np.load(os.path.join(PROCESSED_DIR, "X_test.npy"))
    yr_test  = np.load(os.path.join(PROCESSED_DIR, "yr_test.npy"))
    yc_test  = np.load(os.path.join(PROCESSED_DIR, "yc_test.npy"))

    print(f"\nRunning predictions on {len(X_test)} test samples...")

    mag_preds   = reg_model.predict(X_test)
    alert_preds = cls_model.predict(X_test)

    alert_pred_labels  = le.inverse_transform(alert_preds)
    alert_actual_labels = le.inverse_transform(yc_test)

    df_out = pd.DataFrame({
        "actual_magnitude":    np.round(yr_test, 2),
        "predicted_magnitude": np.round(mag_preds, 2),
        "magnitude_error":     np.round(np.abs(yr_test - mag_preds), 3),
        "actual_alert":        alert_actual_labels,
        "predicted_alert":     alert_pred_labels,
        "correct_alert":       (alert_pred_labels == alert_actual_labels),
    })

    os.makedirs(os.path.dirname(OUTPUT_CSV), exist_ok=True)
    df_out.to_csv(OUTPUT_CSV, index=False)

    # ── Summary Stats ──────────────────────────────────────────
    acc = (df_out["correct_alert"].sum() / len(df_out)) * 100
    mae = df_out["magnitude_error"].mean()
    print(f"\n{'='*40}")
    print(f"  Batch Prediction Summary")
    print(f"{'='*40}")
    print(f"  Total Samples       : {len(df_out)}")
    print(f"  Magnitude MAE       : {mae:.4f}")
    print(f"  Alert Accuracy      : {acc:.2f}%")
    print(f"{'='*40}")
    print(f"\nSample Output (first 10 rows):")
    print(df_out.head(10).to_string(index=False))
    print(f"\nFull results saved → {OUTPUT_CSV}")


def single_predict(reg_model, cls_model, scaler, le, features, row_dict: dict):
    """
    Predict magnitude and alert level for a single earthquake record.

    Parameters
    ----------
    row_dict : dict with raw feature values (before scaling)
    """
    # Build a DataFrame row in the exact feature order
    row = pd.DataFrame([row_dict])

    # Add engineered features
    row["depth_category"] = 0 if row["depth_km"].values[0] < 70 else (
        1 if row["depth_km"].values[0] < 300 else 2
    )
    row["log_fault_distance"]       = np.log1p(row["fault_distance_km"])
    row["vp_vs_ratio"]              = row["p_wave_velocity"] / row["s_wave_velocity"]
    row["energy_proxy"]             = 10 ** (1.5 * row["prev_magnitude"])
    row["gap_magnitude_interaction"] = row["seismic_gap_days"] * row["prev_magnitude"]

    X = row[features].values
    X_scaled = scaler.transform(X)

    mag_pred   = reg_model.predict(X_scaled)[0]
    alert_pred = cls_model.predict(X_scaled)[0]
    alert_proba = cls_model.predict_proba(X_scaled)[0]

    alert_label = le.inverse_transform([alert_pred])[0]
    emoji = ALERT_EMOJI.get(alert_label, "")

    return mag_pred, alert_label, alert_proba, emoji


def interactive_mode():
    """Student-friendly guided prediction demo."""
    print("\n" + "=" * 65)
    print("  KKR Gen AI Innovations — Interactive Earthquake Predictor")
    print("  https://kkrgenaiinnovations.com")
    print("=" * 65)
    print("\nEnter seismic readings below (press Enter for defaults).\n")

    reg_model, cls_model, scaler, le, features = load_artifacts()

    # Default values (moderate earthquake scenario)
    defaults = {
        "latitude":          35.68,
        "longitude":         139.69,
        "depth_km":          25.0,
        "prev_magnitude":    4.5,
        "seismic_gap_days":  120.0,
        "fault_distance_km": 5.0,
        "plate_boundary":    1,
        "soil_type":         1,
        "station_count":     20,
        "p_wave_velocity":   6.5,
        "s_wave_velocity":   3.7,
        "stress_drop_bar":   80.0,
        "b_value":           1.0,
    }

    prompts = {
        "latitude":          "Latitude (-90 to 90)",
        "longitude":         "Longitude (-180 to 180)",
        "depth_km":          "Focal depth in km (0–700)",
        "prev_magnitude":    "Previous earthquake magnitude (1–9)",
        "seismic_gap_days":  "Days since last quake in region",
        "fault_distance_km": "Distance from nearest fault (km)",
        "plate_boundary":    "On plate boundary? (1=Yes / 0=No)",
        "soil_type":         "Soil type (0=Rock, 1=Stiff Soil, 2=Soft Soil)",
        "station_count":     "Number of seismic stations",
        "p_wave_velocity":   "P-wave velocity km/s (5.5–8.5)",
        "s_wave_velocity":   "S-wave velocity km/s (3.0–5.5)",
        "stress_drop_bar":   "Stress drop in bars (10–300)",
        "b_value":           "Regional b-value (0.6–1.4)",
    }

    user_input = {}
    for key, prompt in prompts.items():
        val = input(f"  {prompt} [{defaults[key]}]: ").strip()
        user_input[key] = float(val) if val else defaults[key]

    print("\nPredicting...")
    mag, alert, proba, emoji = single_predict(
        reg_model, cls_model, scaler, le, features, user_input
    )

    print("\n" + "=" * 65)
    print("  PREDICTION RESULT")
    print("=" * 65)
    print(f"  Predicted Magnitude  : {mag:.2f} on the Richter Scale")
    print(f"  Alert Level          : {emoji}  {alert}")
    print(f"\n  Alert Probabilities:")
    for label, p in zip(le.classes_, proba):
        bar = "█" * int(p * 30)
        print(f"    {label:<8} : {p:.2%}  {bar}")
    print("=" * 65)
    _describe_magnitude(mag)


def _describe_magnitude(mag: float):
    """Print a human-readable description of the magnitude."""
    if mag < 2.0:
        desc = "Micro — Not felt by people. Detected only by instruments."
    elif mag < 4.0:
        desc = "Minor — Felt by some people. Minor damage possible."
    elif mag < 5.0:
        desc = "Light — Felt by most people. Some damage to weak structures."
    elif mag < 6.0:
        desc = "Moderate — Significant damage possible to poorly built structures."
    elif mag < 7.0:
        desc = "Strong — Major damage possible across large areas."
    elif mag < 8.0:
        desc = "Major — Serious damage over wider areas. Possible casualties."
    else:
        desc = "Great — Devastating damage over very large areas."

    print(f"\n  Magnitude Class: {desc}")
    print()


# -------------------------------------------------------------------
# MAIN
# -------------------------------------------------------------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Earthquake Prediction")
    parser.add_argument(
        "--interactive", action="store_true",
        help="Run interactive single-prediction mode"
    )
    args = parser.parse_args()

    if args.interactive:
        interactive_mode()
    else:
        batch_predict()
