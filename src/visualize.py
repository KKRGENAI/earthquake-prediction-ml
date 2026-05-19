"""
===========================================================================
  EARTHQUAKE PREDICTION WITH MACHINE LEARNING
  Visualization Script

  KKR Gen AI Innovations | https://kkrgenaiinnovations.com
  Email: info@kkrgenaiinnovations.com | WhatsApp: +1 470-861-6312
===========================================================================

PURPOSE:
  Generates all plots used in the project report and README:
    1. Magnitude distribution histogram
    2. Alert level pie chart
    3. Feature correlation heatmap
    4. Depth vs Magnitude scatter plot
    5. Prediction vs Actual scatter plot
    6. Confusion matrix for classification
    7. Feature importance bar chart

HOW TO RUN:
  python src/visualize.py
"""

import os
import pickle
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")   # non-interactive backend (works without display)
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from sklearn.metrics import confusion_matrix

# -------------------------------------------------------------------
# PATHS
# -------------------------------------------------------------------
RAW_DATA  = os.path.join("data", "raw", "earthquake_data.csv")
PROC_DIR  = os.path.join("data", "processed")
MODELS_DIR = os.path.join("models")
PLOT_DIR  = os.path.join("outputs", "plots")

ALERT_COLORS = {
    "Green": "#2ecc71", "Yellow": "#f1c40f",
    "Orange": "#e67e22", "Red": "#e74c3c",
}
ALERT_ORDER = ["Green", "Yellow", "Orange", "Red"]
PALETTE = sns.color_palette("husl", 8)

sns.set_theme(style="whitegrid", palette="husl")
os.makedirs(PLOT_DIR, exist_ok=True)


# -------------------------------------------------------------------
# HELPERS
# -------------------------------------------------------------------
def _save(fig, name: str):
    path = os.path.join(PLOT_DIR, name)
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {path}")


def _add_watermark(ax, text="KKR Gen AI Innovations"):
    ax.text(
        0.99, 0.01, text,
        transform=ax.transAxes, fontsize=7,
        color="gray", ha="right", va="bottom", alpha=0.6,
    )


# -------------------------------------------------------------------
# PLOT 1 — Magnitude Distribution
# -------------------------------------------------------------------
def plot_magnitude_distribution(df: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.hist(df["magnitude"], bins=50, color="#3498db", edgecolor="white", alpha=0.85)
    ax.axvline(df["magnitude"].mean(), color="#e74c3c", lw=2,
               linestyle="--", label=f"Mean = {df['magnitude'].mean():.2f}")
    ax.set_xlabel("Richter Magnitude", fontsize=13)
    ax.set_ylabel("Count", fontsize=13)
    ax.set_title("Earthquake Magnitude Distribution", fontsize=15, fontweight="bold")
    ax.legend()
    _add_watermark(ax)
    _save(fig, "01_magnitude_distribution.png")


# -------------------------------------------------------------------
# PLOT 2 — Alert Level Pie Chart
# -------------------------------------------------------------------
def plot_alert_pie(df: pd.DataFrame):
    counts = df["alert_level"].value_counts().reindex(ALERT_ORDER).fillna(0)
    colors = [ALERT_COLORS[k] for k in ALERT_ORDER]
    fig, ax = plt.subplots(figsize=(7, 7))
    wedges, texts, autotexts = ax.pie(
        counts, labels=counts.index, colors=colors,
        autopct="%1.1f%%", startangle=140,
        wedgeprops={"edgecolor": "white", "linewidth": 2},
    )
    for at in autotexts:
        at.set_fontsize(11)
    ax.set_title("Alert Level Distribution", fontsize=15, fontweight="bold")
    _add_watermark(ax)
    _save(fig, "02_alert_level_distribution.png")


# -------------------------------------------------------------------
# PLOT 3 — Correlation Heatmap
# -------------------------------------------------------------------
def plot_correlation_heatmap(df: pd.DataFrame):
    numeric_df = df.select_dtypes(include=[np.number])
    corr = numeric_df.corr()
    fig, ax = plt.subplots(figsize=(13, 10))
    mask = np.triu(np.ones_like(corr, dtype=bool))
    sns.heatmap(
        corr, mask=mask, annot=True, fmt=".2f",
        cmap="coolwarm", center=0, linewidths=0.5,
        ax=ax, annot_kws={"size": 8},
    )
    ax.set_title("Feature Correlation Heatmap", fontsize=15, fontweight="bold")
    _add_watermark(ax)
    _save(fig, "03_correlation_heatmap.png")


# -------------------------------------------------------------------
# PLOT 4 — Depth vs Magnitude Scatter
# -------------------------------------------------------------------
def plot_depth_vs_magnitude(df: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(10, 6))
    for alert in ALERT_ORDER:
        subset = df[df["alert_level"] == alert]
        ax.scatter(
            subset["depth_km"], subset["magnitude"],
            c=ALERT_COLORS[alert], label=alert,
            alpha=0.5, s=15, edgecolors="none",
        )
    ax.set_xlabel("Focal Depth (km)", fontsize=13)
    ax.set_ylabel("Magnitude", fontsize=13)
    ax.set_title("Depth vs Magnitude by Alert Level", fontsize=15, fontweight="bold")
    ax.legend(title="Alert Level")
    _add_watermark(ax)
    _save(fig, "04_depth_vs_magnitude.png")


# -------------------------------------------------------------------
# PLOT 5 — Predicted vs Actual Magnitude
# -------------------------------------------------------------------
def plot_predicted_vs_actual():
    results_csv = os.path.join("outputs", "sample_outputs", "predictions.csv")
    if not os.path.exists(results_csv):
        print("  Skipping plot 5 — run predict.py first.")
        return

    df = pd.read_csv(results_csv)
    fig, ax = plt.subplots(figsize=(8, 8))
    ax.scatter(
        df["actual_magnitude"], df["predicted_magnitude"],
        alpha=0.4, s=15, c="#3498db", edgecolors="none",
    )
    lo = min(df["actual_magnitude"].min(), df["predicted_magnitude"].min()) - 0.2
    hi = max(df["actual_magnitude"].max(), df["predicted_magnitude"].max()) + 0.2
    ax.plot([lo, hi], [lo, hi], "r--", lw=1.5, label="Perfect Prediction")
    ax.set_xlabel("Actual Magnitude", fontsize=13)
    ax.set_ylabel("Predicted Magnitude", fontsize=13)
    ax.set_title("Predicted vs Actual Magnitude", fontsize=15, fontweight="bold")
    ax.legend()
    _add_watermark(ax)
    _save(fig, "05_predicted_vs_actual.png")


# -------------------------------------------------------------------
# PLOT 6 — Confusion Matrix
# -------------------------------------------------------------------
def plot_confusion_matrix():
    yc_test_path = os.path.join(PROC_DIR, "yc_test.npy")
    cls_model_path = os.path.join(MODELS_DIR, "RandomForest_Classifier.pkl")
    X_test_path = os.path.join(PROC_DIR, "X_test.npy")
    le_path = os.path.join(MODELS_DIR, "label_encoder.pkl")

    for p in [yc_test_path, cls_model_path, X_test_path, le_path]:
        if not os.path.exists(p):
            print(f"  Skipping confusion matrix — missing {p}. Run train.py first.")
            return

    yc_test = np.load(yc_test_path)
    X_test  = np.load(X_test_path)

    with open(cls_model_path, "rb") as f:
        model = pickle.load(f)
    with open(le_path, "rb") as f:
        le = pickle.load(f)

    preds = model.predict(X_test)
    cm = confusion_matrix(yc_test, preds)
    labels = le.classes_

    fig, ax = plt.subplots(figsize=(7, 6))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues",
        xticklabels=labels, yticklabels=labels,
        linewidths=0.5, ax=ax,
    )
    ax.set_xlabel("Predicted", fontsize=12)
    ax.set_ylabel("Actual", fontsize=12)
    ax.set_title("Confusion Matrix — Alert Level Classification",
                 fontsize=13, fontweight="bold")
    _add_watermark(ax)
    _save(fig, "06_confusion_matrix.png")


# -------------------------------------------------------------------
# PLOT 7 — Feature Importance
# -------------------------------------------------------------------
def plot_feature_importance():
    model_path   = os.path.join(MODELS_DIR, "RandomForest_Regressor.pkl")
    feat_csv     = os.path.join(PROC_DIR, "feature_names.csv")

    if not os.path.exists(model_path):
        print("  Skipping feature importance — run train.py first.")
        return

    with open(model_path, "rb") as f:
        model = pickle.load(f)

    features = pd.read_csv(feat_csv)["0"].tolist()
    importances = pd.Series(
        model.feature_importances_, index=features
    ).sort_values(ascending=True).tail(13)

    fig, ax = plt.subplots(figsize=(10, 7))
    colors = sns.color_palette("Blues_d", len(importances))
    importances.plot(kind="barh", ax=ax, color=colors)
    ax.set_xlabel("Importance Score", fontsize=12)
    ax.set_title("Feature Importance — Random Forest Regressor",
                 fontsize=14, fontweight="bold")
    _add_watermark(ax)
    _save(fig, "07_feature_importance.png")


# -------------------------------------------------------------------
# MAIN
# -------------------------------------------------------------------
def main():
    print("=" * 60)
    print("  KKR Gen AI Innovations — Generating Visualizations")
    print("=" * 60)

    df = pd.read_csv(RAW_DATA)
    print(f"\nLoaded {len(df)} rows from {RAW_DATA}\n")

    plot_magnitude_distribution(df)
    plot_alert_pie(df)
    plot_correlation_heatmap(df)
    plot_depth_vs_magnitude(df)
    plot_predicted_vs_actual()
    plot_confusion_matrix()
    plot_feature_importance()

    print(f"\nAll plots saved to: {PLOT_DIR}")
    print("Visualization complete!")


if __name__ == "__main__":
    main()
