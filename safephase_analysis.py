import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    classification_report, confusion_matrix, roc_curve, auc,
    precision_recall_curve, average_precision_score, brier_score_loss
)
from sklearn.calibration import calibration_curve
from sklearn.inspection import permutation_importance
from sklearn.preprocessing import label_binarize
import os

def run_deep_analysis():
    data_path = 'preprocessed_data.csv'
    if not os.path.exists(data_path):
        print("Preprocessed data not found.")
        return

    df = pd.read_csv(data_path)

    # Features
    safephase_features = [
        'phase_Follicular', 'phase_Fertility', 'phase_Luteal', 'phase_Menstrual',
        'symptom_burden_7d_avg', 'symptom_burden_7d_std',
        'rhr_7d_avg', 'rmssd_7d_avg', 'sleep_score_7d_avg',
        'activezoneminutes_7d_avg', 'age', 'literacy'
    ]

    # Split
    users = df['id'].unique()
    np.random.seed(42)
    np.random.shuffle(users)
    train_split = int(0.7 * len(users))
    test_split = int(0.85 * len(users))

    train_df = df[df['id'].isin(users[:train_split])]
    test_df = df[df['id'].isin(users[test_split:])]

    X_train = train_df[safephase_features].fillna(0)
    y_train = train_df['i_target']
    X_test = test_df[safephase_features].fillna(0)
    y_test = test_df['i_target']

    # Train SafePhase Model
    rf = RandomForestClassifier(n_estimators=100, random_state=42)
    rf.fit(X_train, y_train)
    y_score = rf.predict_proba(X_test)
    y_pred = rf.predict(X_test)

    # 1. Feature Importance (MDI)
    importances = rf.feature_importances_
    indices = np.argsort(importances)[::-1]
    print("\n--- [Feature Importance (Gini)] ---")
    for f in range(X_train.shape[1]):
        print(f"{f + 1}. {safephase_features[indices[f]]} ({importances[indices[f]]:.4f})")

    # 2. Permutation Importance
    print("\nComputing Permutation Importance (This may take a moment)...")
    perm_importance = permutation_importance(rf, X_test, y_test, n_repeats=10, random_state=42)
    indices_perm = np.argsort(perm_importance.importances_mean)[::-1]
    print("\n--- [Permutation Importance on Test Set] ---")
    for f in range(X_train.shape[1]):
        print(f"{f + 1}. {safephase_features[indices_perm[f]]} ({perm_importance.importances_mean[indices_perm[f]]:.4f} +/- {perm_importance.importances_std[indices_perm[f]]:.4f})")

    # 3. Class Imbalance Analysis
    print("\n--- [Class Imbalance Analysis] ---")
    counts = y_train.value_counts(normalize=True).to_dict()
    print(f"Train Class Distribution: {counts}")

    # 4. ROC and PR Curves Data
    y_test_bin = label_binarize(y_test, classes=[0, 1, 2])
    n_classes = 3

    print("\n--- [ROC-AUC per Class] ---")
    for i in range(n_classes):
        fpr, tpr, _ = roc_curve(y_test_bin[:, i], y_score[:, i])
        roc_auc = auc(fpr, tpr)
        print(f"Class {i} AUC: {roc_auc:.4f}")

    print("\n--- [PR-AUC per Class] ---")
    for i in range(n_classes):
        precision, recall, _ = precision_recall_curve(y_test_bin[:, i], y_score[:, i])
        pr_auc = average_precision_score(y_test_bin[:, i], y_score[:, i])
        print(f"Class {i} Average Precision: {pr_auc:.4f}")

    # 5. Calibration Curve Data
    print("\n--- [Calibration Reliability] ---")
    for i in range(n_classes):
        prob_true, prob_pred = calibration_curve(y_test_bin[:, i], y_score[:, i], n_bins=10)
        print(f"Class {i} Mean Predicted Prob: {np.mean(prob_pred):.4f}, Mean True Prob: {np.mean(prob_true):.4f}")

if __name__ == "__main__":
    run_deep_analysis()
