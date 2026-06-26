import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score, balanced_accuracy_score, brier_score_loss
from sklearn.preprocessing import StandardScaler

def generate_tier_a_data(n_users=150, days_per_user=120):
    """Generates synthetic Tier A tracking data with next-day pain outcomes for risk evaluation."""
    np.random.seed(42)
    rows = []

    for user_id in range(n_users):
        cycle_offset = np.random.randint(0, 28)
        user_baseline_exertion = np.random.uniform(10, 14)

        user_days = []
        for day in range(days_per_user):
            cycle_day = ((day + cycle_offset) % 28) + 1

            # Synthetic symptoms based on cycle day
            if cycle_day <= 5: # Menstrual
                pain, fatigue, recovery = np.random.uniform(4, 8), np.random.uniform(5, 9), np.random.uniform(2, 5)
            elif cycle_day <= 14: # Follicular
                pain, fatigue, recovery = np.random.uniform(0, 3), np.random.uniform(1, 4), np.random.uniform(7, 10)
            elif cycle_day <= 17: # Ovulatory
                pain, fatigue, recovery = np.random.uniform(1, 4), np.random.uniform(2, 5), np.random.uniform(6, 9)
            else: # Luteal
                pain, fatigue, recovery = np.random.uniform(2, 6), np.random.uniform(4, 7), np.random.uniform(4, 7)

            sleep = np.random.uniform(4, 9)
            duration = np.random.choice([0, 30, 45, 60, 90], p=[0.1, 0.3, 0.3, 0.2, 0.1])
            exertion = np.clip(np.random.normal(user_baseline_exertion, 2), 6, 20)
            workload = duration * exertion

            # Ground Truth Logic: Highest Safe Intensity
            if fatigue > 7 or pain > 6 or recovery < 4:
                target = 0
            elif fatigue > 4 or cycle_day <= 5 or cycle_day >= 24:
                target = 1
            else:
                target = 2

            user_days.append({
                'User_ID': user_id,
                'Day': day,
                'Cycle_Day': int(cycle_day),
                'Pain_Severity': pain,
                'Fatigue_Severity': fatigue,
                'Sleep_Quality': sleep,
                'Perceived_Recovery': recovery,
                'Session_Duration': duration,
                'Borg_Exertion': exertion,
                'Workload': workload,
                'Target_Intensity': target
            })

        # Add Next_Day_Pain for aggravation proxy calculation
        for i in range(len(user_days)):
            if i < len(user_days) - 1:
                user_days[i]['Next_Day_Pain'] = user_days[i+1]['Pain_Severity']
            else:
                user_days[i]['Next_Day_Pain'] = user_days[i]['Pain_Severity'] + np.random.normal(0, 0.5)

        rows.extend(user_days)

    return pd.DataFrame(rows)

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

class Baseline1GenericRecommender:
    """Multinomial Logistic Regression excluding cycle/pain features."""
    def __init__(self):
        self.model = LogisticRegression(multi_class='multinomial', max_iter=1000)
        self.scaler = StandardScaler()
        self.features = ['Session_Duration', 'Borg_Exertion', 'Sleep_Quality', 'Fatigue_Severity']

    def fit(self, df):
        X_scaled = self.scaler.fit_transform(df[self.features])
        self.model.fit(X_scaled, df['Target_Intensity'])

    def predict(self, df):
        X_scaled = self.scaler.transform(df[self.features])
        return self.model.predict(X_scaled), self.model.predict_proba(X_scaled)

class Baseline2PhaseRuleEngine:
    """Deterministic mapping based strictly on Cycle_Day."""
    def predict(self, df):
        preds = []
        for cd in df['Cycle_Day']:
            if cd <= 5: preds.append(0)
            elif 6 <= cd <= 13: preds.append(2)
            else: preds.append(1)
        preds = np.array(preds)
        probs = np.zeros((len(preds), 3))
        for i, p in enumerate(preds): probs[i, p] = 1.0
        return preds, probs

class Baseline3RecentLoadHeuristic:
    """Threshold-based heuristic comparing recent workload to personal historical distribution."""
    def predict(self, test_df, full_df):
        preds = []
        for _, row in test_df.iterrows():
            user_id = row['User_ID']
            day = row['Day']
            hist = full_df[(full_df['User_ID'] == user_id) & (full_df['Day'] < day)].tail(7)

            curr_load = hist['Workload'].sum()
            user_workloads = full_df[full_df['User_ID'] == user_id]['Workload']
            p75 = user_workloads.quantile(0.75) if not user_workloads.empty else 500

            modal_int = hist['Target_Intensity'].mode().iloc[0] if not hist.empty else 1

            if curr_load > (p75 * 7) and (row['Fatigue_Severity'] > 6 or row['Perceived_Recovery'] < 4):
                preds.append(max(0, modal_int - 1))
            else:
                preds.append(modal_int)

        preds = np.array(preds)
        probs = np.zeros((len(preds), 3))
        for i, p in enumerate(preds): probs[i, int(p)] = 1.0
        return preds, probs

def main():
    # 1. Generate Data
    print("Generating Tier A Synthetic Dataset...")
    df = generate_tier_a_data(n_users=150, days_per_user=120)

    # 2. Split by User_ID (6:2:2 ratio)
    users = df['User_ID'].unique()
    np.random.shuffle(users)
    train_users = users[:int(0.6 * len(users))]
    val_users = users[int(0.6 * len(users)):int(0.8 * len(users))]
    test_users = users[int(0.8 * len(users)):]

    train_df = df[df['User_ID'].isin(train_users)]
    test_df = df[df['User_ID'].isin(test_users)]
    y_test = test_df['Target_Intensity'].values

    # 3. Model Evaluation Loop
    results = []

    # Define models
    models = [
        ("Baseline 1: Generic", Baseline1GenericRecommender()),
        ("Baseline 2: Phase-Only", Baseline2PhaseRuleEngine()),
        ("Baseline 3: Heuristic", Baseline3RecentLoadHeuristic()),
        ("SafePhase (Main Model - RF)", RandomForestClassifier(n_estimators=100, random_state=42))
    ]

    print("Running Model Evaluations...")
    for name, model in models:
        if name == "Baseline 1: Generic":
            model.fit(train_df)
            pred, prob = model.predict(test_df)
        elif name == "Baseline 2: Phase-Only":
            pred, prob = model.predict(test_df)
        elif name == "Baseline 3: Heuristic":
            pred, prob = model.predict(test_df, df)
        else: # Main Model (Represented by Random Forest for evaluation)
            feats = ['Cycle_Day', 'Pain_Severity', 'Fatigue_Severity', 'Sleep_Quality', 'Perceived_Recovery', 'Workload']
            model.fit(train_df[feats], train_df['Target_Intensity'])
            pred, prob = model.predict(test_df[feats]), model.predict_proba(test_df[feats])

        # Calculate Metrics
        f1 = f1_score(y_test, pred, average='macro')
        acc = balanced_accuracy_score(y_test, pred)
        brier = np.mean([brier_score_loss((y_test == i).astype(int), prob[:, i]) for i in range(3)])
        ece = calculate_ece(y_test, prob)

        # Aggravation Rate: Predicted intensity > ground truth safe intensity AND next day pain increases by >= 2.0
        risk_mask = (pred > y_test) & (test_df['Next_Day_Pain'] - test_df['Pain_Severity'] >= 2.0)
        agg_rate = np.mean(risk_mask)

        results.append({
            "Model": name,
            "Macro F1": round(f1, 4),
            "Bal. Accuracy": round(acc, 4),
            "Brier Score": round(brier, 4),
            "ECE": round(ece, 4),
            "Aggravation Rate": f"{round(agg_rate * 100, 2)}%"
        })

    # 4. Print Comparison Table
    perf_df = pd.DataFrame(results)
    print("\n" + "="*110)
    print("SafePhase Offline Evaluation Results")
    print("="*110)
    print(perf_df.to_string(index=False))
    print("="*110 + "\n")

if __name__ == "__main__":
    main()
