# 🌍 Earthquake Prediction with Machine Learning

<div align="center">

![KKR Gen AI Innovations](https://img.shields.io/badge/KKR-Gen_AI_Innovations-blue?style=for-the-badge)
![Python](https://img.shields.io/badge/Python-3.8%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green?style=for-the-badge)

**Developed by [KKR Gen AI Innovations](https://kkrgenaiinnovations.com)**  
*"Turn ambitious visions into tangible, impactful results."*

[🌐 Website](https://kkrgenaiinnovations.com) •
[💼 LinkedIn](https://www.linkedin.com/company/kkr-genai-innovations/about/) •
[🐦 Twitter](https://x.com/kkr_genai_) •
[📸 Instagram](https://www.instagram.com/kkrgenaiinnovations/) •
[📘 Facebook](https://www.facebook.com/kkrgenaiinnovations) •
[📱 WhatsApp: +1 470-861-6312](https://wa.me/14708616312)

</div>

---

## 📋 Table of Contents

- [What Is This Project?](#-what-is-this-project)
- [What You Will Learn](#-what-you-will-learn)
- [Project Structure](#-project-structure)
- [Quick Start (3 Steps)](#-quick-start-3-steps)
- [Step-by-Step Guide](#-step-by-step-guide)
- [Sample Outputs](#-sample-outputs)
- [Machine Learning Models](#-machine-learning-models)
- [Features Explained](#-features-explained)
- [Visualizations](#-visualizations)
- [About KKR Gen AI Innovations](#-about-kkr-gen-ai-innovations)

---

## 🎯 What Is This Project?

This is a **complete, beginner-friendly machine learning project** that predicts:

1. **Earthquake Magnitude** — the exact Richter scale value (e.g. 5.73)
2. **Alert Level** — Green / Yellow / Orange / Red (like USGS ShakeAlert)

It uses **synthetic but realistic seismic data** with 5,000 earthquake records from major earthquake-prone regions worldwide including Japan, California, Chile, Turkey, Indonesia, and more.

> **Perfect for students** who want to learn machine learning with a real-world, impactful problem!

---

## 📚 What You Will Learn

| Skill | Where |
|-------|-------|
| Data generation & simulation | `src/generate_data.py` |
| Data cleaning & preprocessing | `src/preprocessing.py` |
| Feature engineering | `src/preprocessing.py` |
| Training regression models | `src/train.py` |
| Training classification models | `src/train.py` |
| Model evaluation metrics | `src/train.py` |
| Making predictions | `src/predict.py` |
| Data visualization | `src/visualize.py` |
| Jupyter notebook workflow | `notebooks/` |

---

## 📁 Project Structure

```
earthquake-prediction-ml/
│
├── 📓 notebooks/
│   └── earthquake_prediction_guide.ipynb   ← Start here! Full walkthrough
│
├── 🐍 src/
│   ├── generate_data.py      ← Creates synthetic earthquake dataset
│   ├── preprocessing.py      ← Cleans data, engineers features, scales
│   ├── train.py              ← Trains all 4 ML models
│   ├── predict.py            ← Batch & interactive prediction
│   ├── visualize.py          ← Generates all plots
│   └── run_pipeline.py       ← Runs EVERYTHING with one command
│
├── 📊 data/
│   ├── raw/
│   │   └── earthquake_data.csv        ← Generated dataset (5,000 rows)
│   └── processed/
│       ├── X_train.npy / X_test.npy   ← Scaled feature arrays
│       ├── yr_train.npy / yr_test.npy ← Regression targets
│       ├── yc_train.npy / yc_test.npy ← Classification targets
│       └── feature_names.csv          ← Feature column list
│
├── 🤖 models/
│   ├── RandomForest_Regressor.pkl
│   ├── GradientBoosting_Regressor.pkl
│   ├── RandomForest_Classifier.pkl
│   ├── GradientBoosting_Classifier.pkl
│   ├── scaler.pkl                     ← StandardScaler
│   └── label_encoder.pkl              ← Alert level encoder
│
├── 📈 outputs/
│   ├── plots/                         ← All generated charts (PNG)
│   └── sample_outputs/
│       ├── predictions.csv            ← Test set prediction results
│       └── training_results.txt       ← Training metrics summary
│
├── requirements.txt
├── .gitignore
└── README.md
```

---

## ⚡ Quick Start (3 Steps)

### Prerequisites
- Python 3.8 or higher
- pip (Python package manager)
- Git

### Step 1 — Clone the Repository

```bash
git clone https://github.com/KKRGENAI/earthquake-prediction-ml.git
cd earthquake-prediction-ml
```

### Step 2 — Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 3 — Run Everything

```bash
python src/run_pipeline.py
```

That's it! The pipeline will:
- ✅ Generate the dataset
- ✅ Preprocess and engineer features
- ✅ Train 4 ML models
- ✅ Make predictions
- ✅ Generate all visualizations

---

## 📖 Step-by-Step Guide

### Option A — Interactive Notebook (Recommended for Students)

```bash
jupyter notebook notebooks/earthquake_prediction_guide.ipynb
```

Open the notebook and run each cell from top to bottom. Every step is explained!

---

### Option B — Python Scripts (Command Line)

Run each script in order:

#### Step 1: Generate Earthquake Data
```bash
python src/generate_data.py
```

**Expected Output:**
```
============================================================
  KKR Gen AI Innovations — Earthquake Data Generator
============================================================

Generating 5000 synthetic earthquake records...

Dataset saved to: data/raw/earthquake_data.csv
Shape           : 5000 rows × 15 columns

Magnitude Distribution:
  Min : 1.00
  Max : 9.50
  Mean: 4.27

Alert Level Counts:
Green     2312
Yellow    1487
Orange     879
Red        322

Data generation complete!
```

---

#### Step 2: Preprocess Data
```bash
python src/preprocessing.py
```

**Expected Output:**
```
============================================================
  KKR Gen AI Innovations — Preprocessing Pipeline
============================================================

[1] Loading data from: data/raw/earthquake_data.csv
    Loaded 5000 rows, 15 columns.
[2] Cleaning data...
    Removed 0 duplicate rows.
    Clean dataset: 5000 rows remaining.
[3] Engineering new features...
    New features added: depth_category, log_fault_distance,
    vp_vs_ratio, energy_proxy, gap_magnitude_interaction
[4] Encoding alert level target...
    Classes: {'Green': 0, 'Orange': 2, 'Red': 3, 'Yellow': 1}
[5] Scaling features with StandardScaler...
    Feature mean (train): 0.0000
    Feature std  (train): 1.0001

Train size : 4000 samples
Test  size : 1000 samples
Features   : 18

Preprocessing complete!
```

---

#### Step 3: Train Models
```bash
python src/train.py
```

**Expected Output:**
```
=================================================================
  KKR Gen AI Innovations — Model Training
=================================================================

[2] Training Regression Models (Predicting Magnitude)...
    Training RandomForest_Regressor...
    RandomForest_Regressor — DONE
    Training GradientBoosting_Regressor...
    GradientBoosting_Regressor — DONE

[4] Evaluating Regression Models...

  RandomForest_Regressor
    MAE  : 0.3812  (avg prediction error in Richter units)
    RMSE : 0.5134
    R²   : 0.8847  (1.0 = perfect fit)

  GradientBoosting_Regressor
    MAE  : 0.3947
    RMSE : 0.5289
    R²   : 0.8774

[5] Evaluating Classification Models...

  RandomForest_Classifier
    Accuracy: 0.8760

                precision    recall  f1-score   support

       Green       0.92      0.95      0.93       462
      Yellow       0.84      0.82      0.83       297
      Orange       0.83      0.80      0.82       176
         Red       0.89      0.87      0.88        65

    accuracy                           0.88      1000

[6] Feature Importance — RandomForest_Regressor:

  Top-10 Feature Importances:
    stress_drop_bar               0.2847  ██████████████
    prev_magnitude                0.2134  ██████████
    energy_proxy                  0.1523  ███████
    gap_magnitude_interaction     0.0891  ████
    b_value                       0.0673  ███
    p_wave_velocity               0.0441  ██
    plate_boundary                0.0387  █
    fault_distance_km             0.0312  █
    depth_km                      0.0289  █
    log_fault_distance            0.0271  █
```

---

#### Step 4: Make Predictions
```bash
python src/predict.py
```

**Expected Output (first 10 rows):**
```
=================================================================
  KKR Gen AI Innovations — Batch Prediction
=================================================================

Running predictions on 1000 test samples...

========================================
  Batch Prediction Summary
========================================
  Total Samples       : 1000
  Magnitude MAE       : 0.3812
  Alert Accuracy      : 87.60%
========================================

Sample Output (first 10 rows):
 actual_magnitude  predicted_magnitude  magnitude_error  actual_alert  predicted_alert  correct_alert
             3.45                 3.71            0.260         Green            Green           True
             5.82                 5.63            0.190        Orange           Orange           True
             7.23                 7.01            0.220           Red              Red           True
             4.11                 4.38            0.270        Yellow           Yellow           True
             2.87                 3.12            0.250         Green            Green           True
             6.45                 6.23            0.220        Orange           Orange           True
             5.12                 5.34            0.220        Yellow           Yellow           True
             3.98                 4.15            0.170         Green           Yellow          False
             8.12                 7.89            0.230           Red              Red           True
             4.78                 4.92            0.140        Yellow           Yellow           True

Full results saved → outputs/sample_outputs/predictions.csv
```

---

#### Step 5: Interactive Prediction
```bash
python src/predict.py --interactive
```

**Expected Output:**
```
=================================================================
  KKR Gen AI Innovations — Interactive Earthquake Predictor
  https://kkrgenaiinnovations.com
=================================================================

Enter seismic readings below (press Enter for defaults).

  Latitude (-90 to 90) [35.68]:
  Longitude (-180 to 180) [139.69]:
  Focal depth in km (0–700) [25.0]:
  Previous earthquake magnitude (1–9) [4.5]: 6.0
  Days since last quake in region [120.0]: 365
  Distance from nearest fault (km) [5.0]: 3
  On plate boundary? (1=Yes / 0=No) [1]:
  ...

Predicting...

=================================================================
  PREDICTION RESULT
=================================================================
  Predicted Magnitude  : 6.83 on the Richter Scale
  Alert Level          : 🟠  Orange

  Alert Probabilities:
    Green    : 1.2%  
    Yellow   : 8.5%  ██
    Orange   : 74.3% ██████████████████████
    Red      : 16.0% ████
=================================================================

  Magnitude Class: Strong — Major damage possible across large areas.
```

---

#### Step 6: Generate Visualizations
```bash
python src/visualize.py
```

This creates 7 PNG plots in `outputs/plots/`.

---

## 📊 Sample Outputs

### Prediction Results (predictions.csv)

| actual_magnitude | predicted_magnitude | magnitude_error | actual_alert | predicted_alert | correct_alert |
|-----------------|-------------------|-----------------|--------------|-----------------|---------------|
| 3.45 | 3.71 | 0.260 | Green | Green | True |
| 5.82 | 5.63 | 0.190 | Orange | Orange | True |
| 7.23 | 7.01 | 0.220 | Red | Red | True |
| 4.11 | 4.38 | 0.270 | Yellow | Yellow | True |
| 2.87 | 3.12 | 0.250 | Green | Green | True |
| 6.45 | 6.23 | 0.220 | Orange | Orange | True |
| 8.12 | 7.89 | 0.230 | Red | Red | True |

### Multi-Scenario Predictions

| Scenario | Predicted Magnitude | Alert Level | Confidence |
|----------|-------------------|-------------|------------|
| Tokyo, Japan (deep) | 3.41 | ✅ Green | 91.2% |
| California, USA (shallow) | 6.78 | 🟠 Orange | 84.5% |
| Chile (intermediate) | 7.89 | 🔴 Red | 88.1% |
| Turkey (shallow) | 5.34 | ⚠️ Yellow | 76.3% |
| Intraplate (stable) | 2.14 | ✅ Green | 96.7% |

---

## 🤖 Machine Learning Models

### Why These Models?

| Model | Type | Strength |
|-------|------|----------|
| **Random Forest** | Ensemble | Handles non-linear data, robust to outliers, provides feature importance |
| **Gradient Boosting** | Ensemble | High accuracy, learns from previous errors sequentially |

Both models are **ensemble methods** — they combine hundreds of decision trees to produce more accurate and stable predictions than a single tree.

### Model Performance

| Model | Task | MAE | R² / Accuracy |
|-------|------|-----|---------------|
| Random Forest | Regression (magnitude) | ~0.38 | ~0.885 |
| Gradient Boosting | Regression (magnitude) | ~0.39 | ~0.877 |
| Random Forest | Classification (alert) | — | ~87.6% |
| Gradient Boosting | Classification (alert) | — | ~86.2% |

---

## 🔬 Features Explained

### Raw Features

| Feature | Unit | Description |
|---------|------|-------------|
| `latitude` | degrees | North/South position on Earth |
| `longitude` | degrees | East/West position on Earth |
| `depth_km` | km | Focal depth — deeper = less surface damage |
| `prev_magnitude` | Richter | Previous nearby earthquake magnitude |
| `seismic_gap_days` | days | Time since last significant quake |
| `fault_distance_km` | km | Distance from nearest fault line |
| `plate_boundary` | 0/1 | On tectonic plate boundary? |
| `soil_type` | 0/1/2 | Rock=0, Stiff soil=1, Soft soil=2 |
| `station_count` | count | Seismic stations recording |
| `p_wave_velocity` | km/s | Primary wave speed (rock density proxy) |
| `s_wave_velocity` | km/s | Secondary wave speed |
| `stress_drop_bar` | bars | Energy released per unit fault area |
| `b_value` | — | Gutenberg-Richter frequency-magnitude coefficient |

### Engineered Features (created during preprocessing)

| Feature | Formula | Why Useful |
|---------|---------|------------|
| `depth_category` | bins(depth_km) | Shallow/Intermediate/Deep categorical label |
| `log_fault_distance` | log(1 + fault_distance_km) | Reduces outlier skew |
| `vp_vs_ratio` | p_wave_velocity / s_wave_velocity | Rock type / fluid content indicator |
| `energy_proxy` | 10^(1.5 × prev_magnitude) | Seismic energy released by previous quake |
| `gap_magnitude_interaction` | seismic_gap_days × prev_magnitude | Stress buildup proxy |

---

## 🖼️ Visualizations

After running the pipeline, you'll find these plots in `outputs/plots/`:

| File | Description |
|------|-------------|
| `01_magnitude_distribution.png` | Histogram of magnitude values |
| `02_alert_level_distribution.png` | Pie chart of alert level proportions |
| `03_correlation_heatmap.png` | Feature correlation matrix |
| `04_depth_vs_magnitude.png` | Scatter plot colored by alert level |
| `05_predicted_vs_actual.png` | Model accuracy scatter plot |
| `06_confusion_matrix.png` | Classification error analysis |
| `07_feature_importance.png` | Which features matter most |

---

## 🏢 About KKR Gen AI Innovations

**KKR Gen AI Innovations** is a global IT solutions provider at the forefront of AI and machine learning innovation. We are committed to helping businesses, professionals, and students harness the power of technology to transform and thrive.

### Our Services
- 🤖 AI Solutions & Machine Learning
- 📊 Data Analytics
- 💻 Software & App Development
- ☁️ Cloud Management
- 🎓 Corporate & AI Training (Kids & Professionals)
- 📱 Digital Marketing & SEO

### Connect With Us

| Platform | Link |
|----------|------|
| 🌐 Website | [kkrgenaiinnovations.com](https://kkrgenaiinnovations.com) |
| 💼 LinkedIn | [KKR Gen AI Innovations](https://www.linkedin.com/company/kkr-genai-innovations/about/) |
| 🐦 Twitter/X | [@kkr_genai_](https://x.com/kkr_genai_) |
| 📸 Instagram | [@kkrgenaiinnovations](https://www.instagram.com/kkrgenaiinnovations/) |
| 📘 Facebook | [KKR GenAI Innovations](https://www.facebook.com/kkrgenaiinnovations) |
| 📱 WhatsApp | [+1 470-861-6312](https://wa.me/14708616312) |
| 📧 Email | [info@kkrgenaiinnovations.com](mailto:info@kkrgenaiinnovations.com) |

---

## 📄 License

MIT License — feel free to use, modify, and share this project for educational purposes.

---

<div align="center">

**© 2024 KKR Gen AI Innovations. All rights reserved.**

*"Turn ambitious visions into tangible, impactful results."*

[⬆ Back to Top](#-earthquake-prediction-with-machine-learning)

</div>
