import pandas as pd
import numpy as np
import os
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score, brier_score_loss
from safephase_preprocess import preprocess_safephase

def calculate_ece(y_true, y_prob, n_bins=10):
    """Calculates Expected Calibration Error (ECE)."""
    bin_boundaries = np.linspace(0, 1, n_bins + 1)
    ece = 0
    confidences = np.max(y_prob, axis=1)
    predictions = np.argmax(y_prob, axis=1)
    accuracies = (predictions == y_true)

    for i in range(n_bins):
        mask = (confidences > bin_boundaries[i]) & (confidences <= bin_boundaries[i + 1])
        if np.any(mask):
            bin_acc = np.mean(accuracies[mask])
            bin_conf = np.mean(confidences[mask])
            ece += np.abs(bin_acc - bin_conf) * (np.sum(mask) / len(y_true))
    return ece

# --- METHODOLOGY COMPLIANT RECOMMENDER CLASSES ---

class PhaseOnlyRecommender:
    """Methodology: Rule-based mapping strictly based on Phase."""
    def predict(self, df):
        preds = []
        for _, row in df.iterrows():
            # Standard Cycle-Syncing Heuristic
            if row.get('phase_Menstrual', 0) == 1: preds.append(0) # Low
            elif row.get('phase_Follicular', 0) == 1 or row.get('phase_Fertility', 0) == 1: preds.append(2) # High
            else: preds.append(1) # Luteal -> Moderate
        preds = np.array(preds)
        probs = np.zeros((len(preds), 3))
        for i, p in enumerate(preds): probs[i, p] = 1.0
        return preds, probs

class RecentLoadHeuristic:
    """Methodology: Deterministic heuristic using workload history thresholds."""
    def __init__(self, train_df):
        # Calculate population quantiles from training data to establish 'standards'
        self.p33 = train_df['activezoneminutes_7d_avg'].quantile(0.33)
        self.p66 = train_df['activezoneminutes_7d_avg'].quantile(0.66)

    def predict(self, test_df):
        preds = []
        for val in test_df['activezoneminutes_7d_avg']:
            if val <= self.p33: preds.append(0)
            elif val <= self.p66: preds.append(1)
            else: preds.append(2)
        preds = np.array(preds)
        probs = np.zeros((len(preds), 3))
        for i, p in enumerate(preds): probs[i, int(p)] = 1.0
        return preds, probs

def main():
    # 1. Preprocessing (Ensuring fresh run)
    df = preprocess_safephase()

    # 2. Participant-level split (70/15/15) - Corrected for no leakage
    users = df['id'].unique()
    np.random.seed(42) # Consistency
    np.random.shuffle(users)

    n_train = int(0.7 * len(users))
    n_val = int(0.15 * len(users))

    train_users = users[:n_train]
    test_users = users[n_train + n_val:]

    train_df = df[df['id'].isin(train_users)]
    test_df = df[df['id'].isin(test_users)]
    y_test = test_df['i_target'].values

    # 3. Methodology Feature Sets (STRICT ISOLATION)
    generic_feats = ['activezoneminutes_7d_avg', 'age', 'literacy']
    safephase_feats = [
        'phase_Follicular', 'phase_Fertility', 'phase_Luteal', 'phase_Menstrual',
        'symptom_burden_7d_avg', 'symptom_burden_7d_std',
        'rhr_7d_avg', 'rmssd_7d_avg', 'sleep_score_7d_avg',
        'activezoneminutes_7d_avg', 'age', 'literacy'
    ]

    results = []

    # --- EXECUTION ---

    # 1. Generic Recommender (Logistic Regression)
    # Methodology: Demographics + Activity only.
    print("Running: Generic Recommender...")
    m1 = LogisticRegression(multi_class='multinomial', max_iter=2000)
    m1.fit(train_df[generic_feats].fillna(0), train_df['i_target'])
    p1 = m1.predict(test_df[generic_feats].fillna(0))
    pb1 = m1.predict_proba(test_df[generic_feats].fillna(0))

    # 2. Phase-only Recommender (Rule-based)
    # Methodology: Phase mapping only.
    print("Running: Phase-only Recommender...")
    m2 = PhaseOnlyRecommender()
    p2, pb2 = m2.predict(test_df)

    # 3. Recent-load Heuristic (Population Thresholds)
    # Methodology: Workload history only.
    print("Running: Recent-load Heuristic...")
    m3 = RecentLoadHeuristic(train_df)
    p3, pb3 = m3.predict(test_df)

    # 4. SafePhase Recommender (Random Forest)
    # Methodology: Holistic (Phase + Symptoms + Recovery + Load).
    print("Running: SafePhase Recommender...")
    m4 = RandomForestClassifier(n_estimators=100, random_state=42)
    m4.fit(train_df[safephase_feats].fillna(0), train_df['i_target'])
    p4 = m4.predict(test_df[safephase_feats].fillna(0))
    pb4 = m4.predict_proba(test_df[safephase_feats].fillna(0))

    # --- EVALUATION METRICS ---
    eval_list = [
        ("Generic (LogReg)", p1, pb1),
        ("Phase-only (Rule)", p2, pb2),
        ("Recent-load (Heuristic)", p3, pb3),
        ("SafePhase (RF)", p4, pb4)
    ]

    for name, pred, prob in eval_list:
        f1 = f1_score(y_test, pred, average='macro')
        brier = np.mean([brier_score_loss((y_test == i).astype(int), prob[:, i]) for i in range(3)])
        ece = calculate_ece(y_test, prob)
        # Aggravation Rate: Recommended > Target AND Safety Proxy Triggered
        agg_mask = (pred > test_df['i_target']) & (test_df['safety_proxy'] == 1)
        agg_rate = np.mean(agg_mask)

        results.append({
            "Recommender Philosophy": name,
            "Macro F1": round(f1, 4),
            "Brier Score": round(brier, 4),
            "ECE": round(ece, 4),
            "Agg. Rate": f"{round(agg_rate * 100, 2)}%"
        })

    # --- OUTPUT ---
    print("\n" + "="*85)
    print("FINAL BASELINE RESULTS FOR CHAPTER 4")
    print("="*85)
    print(pd.DataFrame(results).to_string(index=False))
    print("="*85 + "\n")

if __name__ == "__main__":
    main()
