"""
===========================================================================
  EARTHQUAKE PREDICTION WITH MACHINE LEARNING
  Model Training Script

  KKR Gen AI Innovations | https://kkrgenaiinnovations.com
  Email: info@kkrgenaiinnovations.com | WhatsApp: +1 470-861-6312
===========================================================================

MODELS TRAINED:
  1. Random Forest Regressor       → Predicts earthquake magnitude (float)
  2. Gradient Boosting Regressor   → Predicts earthquake magnitude (float)
  3. Random Forest Classifier      → Predicts alert level (Green/Yellow/Orange/Red)
  4. Gradient Boosting Classifier  → Predicts alert level

HOW TO RUN:
  python src/train.py
"""

import os
import pickle
import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (
    mean_absolute_error, mean_squared_error, r2_score,
    accuracy_score, classification_report, confusion_matrix,
)

# -------------------------------------------------------------------
# PATHS
# -------------------------------------------------------------------
PROCESSED_DIR = os.path.join("data", "processed")
MODELS_DIR    = os.path.join("models")
RESULTS_PATH  = os.path.join("outputs", "sample_outputs", "training_results.txt")

ALERT_LABELS = ["Green", "Yellow", "Orange", "Red"]


def load_processed_data():
    print("[1] Loading processed data...")
    X_train = np.load(os.path.join(PROCESSED_DIR, "X_train.npy"))
    X_test  = np.load(os.path.join(PROCESSED_DIR, "X_test.npy"))
    yr_train = np.load(os.path.join(PROCESSED_DIR, "yr_train.npy"))
    yr_test  = np.load(os.path.join(PROCESSED_DIR, "yr_test.npy"))
    yc_train = np.load(os.path.join(PROCESSED_DIR, "yc_train.npy"))
    yc_test  = np.load(os.path.join(PROCESSED_DIR, "yc_test.npy"))
    features = pd.read_csv(
        os.path.join(PROCESSED_DIR, "feature_names.csv")
    )["0"].tolist()
    print(f"    X_train: {X_train.shape}  |  X_test: {X_test.shape}")
    return X_train, X_test, yr_train, yr_test, yc_train, yc_test, features


# -------------------------------------------------------------------
# REGRESSION TRAINING
# -------------------------------------------------------------------
def train_regressors(X_train, yr_train):
    print("\n[2] Training Regression Models (Predicting Magnitude)...")

    models = {
        "RandomForest_Regressor": RandomForestRegressor(
            n_estimators=200,
            max_depth=12,
            min_samples_split=5,
            random_state=42,
            n_jobs=-1,
        ),
        "GradientBoosting_Regressor": GradientBoostingRegressor(
            n_estimators=200,
            learning_rate=0.05,
            max_depth=5,
            subsample=0.8,
            random_state=42,
        ),
    }

    trained = {}
    for name, model in models.items():
        print(f"    Training {name}...")
        model.fit(X_train, yr_train)
        trained[name] = model
        print(f"    {name} — DONE")

    return trained


# -------------------------------------------------------------------
# CLASSIFICATION TRAINING
# -------------------------------------------------------------------
def train_classifiers(X_train, yc_train):
    print("\n[3] Training Classification Models (Predicting Alert Level)...")

    models = {
        "RandomForest_Classifier": RandomForestClassifier(
            n_estimators=200,
            max_depth=12,
            min_samples_split=5,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1,
        ),
        "GradientBoosting_Classifier": GradientBoostingClassifier(
            n_estimators=200,
            learning_rate=0.05,
            max_depth=5,
            subsample=0.8,
            random_state=42,
        ),
    }

    trained = {}
    for name, model in models.items():
        print(f"    Training {name}...")
        model.fit(X_train, yc_train)
        trained[name] = model
        print(f"    {name} — DONE")

    return trained


# -------------------------------------------------------------------
# EVALUATION
# -------------------------------------------------------------------
def evaluate_regressors(models: dict, X_test, yr_test) -> dict:
    print("\n[4] Evaluating Regression Models...")
    results = {}
    for name, model in models.items():
        preds = model.predict(X_test)
        mae  = mean_absolute_error(yr_test, preds)
        rmse = np.sqrt(mean_squared_error(yr_test, preds))
        r2   = r2_score(yr_test, preds)
        results[name] = {"MAE": mae, "RMSE": rmse, "R2": r2, "preds": preds}
        print(f"\n  {name}")
        print(f"    MAE  : {mae:.4f}  (avg prediction error in Richter units)")
        print(f"    RMSE : {rmse:.4f}")
        print(f"    R²   : {r2:.4f}  (1.0 = perfect fit)")
    return results


def evaluate_classifiers(models: dict, X_test, yc_test) -> dict:
    print("\n[5] Evaluating Classification Models...")
    results = {}
    for name, model in models.items():
        preds = model.predict(X_test)
        acc   = accuracy_score(yc_test, preds)
        report = classification_report(
            yc_test, preds,
            target_names=ALERT_LABELS,
            output_dict=False,
        )
        cm = confusion_matrix(yc_test, preds)
        results[name] = {"Accuracy": acc, "Report": report, "CM": cm, "preds": preds}
        print(f"\n  {name}")
        print(f"    Accuracy: {acc:.4f}")
        print(f"\n{report}")
    return results


# -------------------------------------------------------------------
# FEATURE IMPORTANCE
# -------------------------------------------------------------------
def print_feature_importance(model, feature_names: list, top_n: int = 10):
    importances = pd.Series(
        model.feature_importances_, index=feature_names
    ).sort_values(ascending=False).head(top_n)
    print(f"\n  Top-{top_n} Feature Importances:")
    for feat, imp in importances.items():
        bar = "█" * int(imp * 50)
        print(f"    {feat:<30} {imp:.4f}  {bar}")
    return importances


# -------------------------------------------------------------------
# SAVE MODELS
# -------------------------------------------------------------------
def save_models(reg_models: dict, cls_models: dict):
    os.makedirs(MODELS_DIR, exist_ok=True)
    for name, model in {**reg_models, **cls_models}.items():
        path = os.path.join(MODELS_DIR, f"{name}.pkl")
        with open(path, "wb") as f:
            pickle.dump(model, f)
        print(f"    Saved: {path}")


# -------------------------------------------------------------------
# SAVE RESULTS SUMMARY
# -------------------------------------------------------------------
def save_results_summary(reg_results: dict, cls_results: dict):
    os.makedirs(os.path.dirname(RESULTS_PATH), exist_ok=True)
    lines = []
    lines.append("=" * 65)
    lines.append("  KKR Gen AI Innovations — Earthquake Prediction Results")
    lines.append("  https://kkrgenaiinnovations.com")
    lines.append("=" * 65)

    lines.append("\n--- REGRESSION RESULTS (Magnitude Prediction) ---")
    for name, res in reg_results.items():
        lines.append(f"\n{name}")
        lines.append(f"  MAE  : {res['MAE']:.4f}")
        lines.append(f"  RMSE : {res['RMSE']:.4f}")
        lines.append(f"  R²   : {res['R2']:.4f}")

    lines.append("\n--- CLASSIFICATION RESULTS (Alert Level Prediction) ---")
    for name, res in cls_results.items():
        lines.append(f"\n{name}")
        lines.append(f"  Accuracy : {res['Accuracy']:.4f}")
        lines.append(f"\n{res['Report']}")

    with open(RESULTS_PATH, "w") as f:
        f.write("\n".join(lines))
    print(f"\n  Results saved → {RESULTS_PATH}")


# -------------------------------------------------------------------
# MAIN
# -------------------------------------------------------------------
def main():
    print("=" * 65)
    print("  KKR Gen AI Innovations — Model Training")
    print("=" * 65)

    X_train, X_test, yr_train, yr_test, yc_train, yc_test, features = \
        load_processed_data()

    reg_models = train_regressors(X_train, yr_train)
    cls_models = train_classifiers(X_train, yc_train)

    reg_results = evaluate_regressors(reg_models, X_test, yr_test)
    cls_results = evaluate_classifiers(cls_models, X_test, yc_test)

    # Feature importance for best regressor
    print("\n[6] Feature Importance — RandomForest_Regressor:")
    print_feature_importance(reg_models["RandomForest_Regressor"], features)

    print("\n[7] Saving models...")
    save_models(reg_models, cls_models)
    save_results_summary(reg_results, cls_results)

    print("\n" + "=" * 65)
    print("  Training complete! Models saved to /models/")
    print("  Next step: run  python src/predict.py")
    print("=" * 65)


if __name__ == "__main__":
    main()
