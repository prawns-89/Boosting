# Social Media Bot Detection 🤖

A Machine Learning project focused on detecting bot accounts on social media platforms by comparing different ensemble methods, handling severe class imbalance, and tuning decision thresholds.

## Overview

Social media platforms are flooded with automated bot accounts that manipulate algorithms and user sentiment. This project trains and evaluates tree-based ensemble models (**XGBoost** and **AdaBoost**) to classify accounts as humans or bots based on their engagement metrics, account age, and activity patterns.

Key challenges addressed in this project:
- **High Dimensionality**: Filtering down from 85 raw features to the top 20 most predictive features.
- **Extreme Class Imbalance**: Bots represent a tiny fraction (~8%) of the total dataset.
- **Recall vs. Precision Trade-offs**: Tuning models to actively catch bots without falsely flagging normal users.

## 🚀 Experiments & Methodology

We conducted several experiments to find the optimal configuration for bot detection:

1. **Baseline XGBoost**: Demonstrated excellent overall accuracy but struggled slightly with minority class recall due to imbalance.
2. **AdaBoost (No Oversampling)**: Found the optimal F1-score by automatically tuning the probability decision threshold down to `0.45` to catch more bots.
3. **AdaBoost (With Oversampling)**: We addressed the class imbalance by randomly oversampling the minority class to a **1:2 ratio** (bots to humans). The model naturally adapted by requiring a higher confidence threshold (`0.55`), achieving the exact same optimal F1-score while being trained on a more balanced representation.

### Final Best Metrics (AdaBoost, Auto-Tuned Threshold)
* **Accuracy**: 90.62%
* **Bot Recall**: 47%
* **Bot Precision**: 41%
* **F1-Score**: 0.44

## 📁 Project Structure

```text
├── data/                  # Dataset directory (ignored in git to save space)
├── models/                # Saved serialized models (.json, .joblib)
├── notebooks/             # Jupyter notebooks for exploratory data analysis
├── results/               # Generated ROC curves, confusion matrices, and feature importances
│   ├── ada_fs_no_os/      # Results for AdaBoost (No Oversampling)
│   ├── ada_fs_os_ratio0.5/# Results for AdaBoost (1:2 Oversampling)
│   └── raw/               # Baseline XGBoost results
├── src/
│   ├── data/              # Data generation and processing scripts
│   └── models/            # Core training and evaluation scripts (XGBoost, AdaBoost)
├── requirements.txt       # Python dependencies
└── README.md
```

## 🛠️ How to Run

1. **Install Dependencies**
   ```bash
   pip install -r requirements.txt
   ```

2. **Run the AdaBoost Feature Selection Experiments**
   This script automatically filters the top 20 features, runs the oversampling vs non-oversampling pipelines, dynamically tunes the probability threshold, and saves all plots.
   ```bash
   python src/models/ada_model_experiments.py
   ```

3. **Run the Baseline XGBoost Model**
   ```bash
   python src/models/xgb_model_raw.py
   ```

## 📊 Key Findings (Feature Importance)
Across all models, the most predictive features for identifying bots consistently involved:
1. `is_verified`: Verified accounts are almost never bots.
2. `followers_count`: Bots tend to have artificially low or highly specific follower counts.
3. `bio_length`: Bots often have missing or unusually short/generic bios.
4. `friends_per_day_lifetime`: Aggressive following behavior over the account's lifespan is a strong indicator. 

*See the `results/` folder for detailed Confusion Matrices and Precision-Recall curves.*
