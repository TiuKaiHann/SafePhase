import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GroupShuffleSplit
import os

def preprocess_safephase(data_dir='dataset', output_file='preprocessed_data.csv'):
    print("Starting SafePhase Preprocessing (v1.2)...")

    # 1. Load Datasets
    df_self = pd.read_csv(f'{data_dir}/hormones_and_selfreport.csv')
    df_sub = pd.read_csv(f'{data_dir}/subject-info.csv')
    df_rhr = pd.read_csv(f'{data_dir}/resting_heart_rate.csv')
    df_sleep = pd.read_csv(f'{data_dir}/sleep_score.csv')
    df_hrv = pd.read_csv(f'{data_dir}/heart_rate_variability_details.csv')
    df_exec = pd.read_csv(f'{data_dir}/exercise.csv')

    # 2. Ordinal Mappings
    likert_map = {
        'Not at all': 0, 'Very Low/Little': 1, 'Low': 2,
        'Moderate': 3, 'High': 4, 'Very High': 5
    }
    flow_map = {
        'Not at all': 0, 'Spotting / Very Light': 1, 'Light': 2,
        'Somewhat Light': 3, 'Moderate': 4, 'Somewhat Heavy': 5,
        'Heavy': 6, 'Very Heavy': 7
    }
    lit_map = {
        'Non-existent': 0, 'Low': 1, 'Medium': 2, 'High': 3, 'Expert': 4
    }

    # Apply Symptom Mapping
    symptoms = ['fatigue', 'cramps', 'headaches', 'sorebreasts', 'sleepissue',
                'moodswing', 'stress', 'foodcravings', 'indigestion', 'bloating',
                'appetite', 'exerciselevel']

    for s in symptoms:
        df_self[s] = df_self[s].map(likert_map).fillna(0)

    df_self['flow_volume'] = df_self['flow_volume'].map(flow_map).fillna(0)
    df_self['symptom_burden'] = df_self[symptoms].sum(axis=1)

    # 3. Aggregations
    # HRV: Daily mean per participant
    df_hrv_daily = df_hrv.groupby(['id', 'day_in_study'])['rmssd'].mean().reset_index()

    # Exercise: Parse JSON activezoneminutes and handle heart rate
    import ast
    def parse_azm(val):
        if pd.isna(val) or str(val).strip() == "": return 0
        try:
            # The data uses single quotes, so ast.literal_eval is safer than json.loads
            d = ast.literal_eval(val)
            return d.get('totalMinutes', 0)
        except:
            return 0

    df_exec['activezoneminutes'] = df_exec['activezoneminutes'].apply(parse_azm)

    # Exercise: Daily totals
    df_exec_daily = df_exec.groupby(['id', 'start_day_in_study']).agg({
        'duration': 'sum',
        'activezoneminutes': 'sum',
        'averageheartrate': 'mean'
    }).reset_index().rename(columns={'start_day_in_study': 'day_in_study'})

    # 4. Merging
    # Join subject info for age
    df = df_self.merge(df_sub[['id', 'birth_year', 'self_report_menstrual_health_literacy']], on='id', how='left')
    df['age'] = 2024 - df['birth_year']
    df['max_hr'] = 220 - df['age']
    df['literacy'] = df['self_report_menstrual_health_literacy'].map(lit_map).fillna(2)

    # Join Physiology
    df = df.merge(df_rhr[['id', 'day_in_study', 'value']], on=['id', 'day_in_study'], how='left').rename(columns={'value': 'rhr'})
    df = df.merge(df_sleep[['id', 'day_in_study', 'overall_score']], on=['id', 'day_in_study'], how='left').rename(columns={'overall_score': 'sleep_score'})
    df = df.merge(df_hrv_daily, on=['id', 'day_in_study'], how='left')
    df = df.merge(df_exec_daily, on=['id', 'day_in_study'], how='left')

    # 5. Target Construction (Observed Intensity)
    def get_intensity(row):
        # Using 55% and 70% of MaxHR for Moderate/High bands
        azm = row['activezoneminutes'] if not pd.isna(row['activezoneminutes']) else 0
        hr_pct = (row['averageheartrate'] / row['max_hr']) if not pd.isna(row['averageheartrate']) else 0

        if azm >= 30 or hr_pct >= 0.70:
            return 2 # High
        if azm >= 10 or hr_pct >= 0.55:
            return 1 # Moderate
        return 0 # Low

    df['i_obs'] = df.apply(get_intensity, axis=1)

    # 6. Safety Proxy Construction (Outcome-based)
    # Sort for temporal shifts
    df = df.sort_values(['id', 'day_in_study'])

    # Aggravation: (S_t+1 + S_t+2) > (S_t-1 + S_t-2) + 2.0
    # Note: Using shift() per participant group
    g = df.groupby('id')
    s_prev = g['symptom_burden'].shift(1).fillna(0) + g['symptom_burden'].shift(2).fillna(0)
    s_next = g['symptom_burden'].shift(-1).fillna(0) + g['symptom_burden'].shift(-2).fillna(0)

    # Normalizing shift-sum (averaging 2 days vs 2 days)
    df['safety_proxy'] = ((s_next/2) > (s_prev/2) + 2.0).astype(int)

    # 7. Final Target: Highest Suitable Intensity
    df['i_target'] = df.apply(lambda x: max(0, x['i_obs'] - 1) if x['safety_proxy'] == 1 else x['i_obs'], axis=1)

    # 8. Rolling Features (7-day Window)
    # Important: Features at Day T use data from [T-7, T-1]
    features_to_roll = ['symptom_burden', 'rhr', 'rmssd', 'sleep_score', 'activezoneminutes']

    for feat in features_to_roll:
        df[f'{feat}_7d_avg'] = g[feat].transform(lambda x: x.shift(1).rolling(window=7, min_periods=1).mean())
        df[f'{feat}_7d_std'] = g[feat].transform(lambda x: x.shift(1).rolling(window=7, min_periods=1).std())

    # Phase One-Hot
    df = pd.get_dummies(df, columns=['phase'], prefix='phase')

    # 9. Cleanup and Save
    # Drop columns that are raw/not useful for prediction
    drop_cols = ['birth_year', 'self_report_menstrual_health_literacy', 'duration', 'averageheartrate']
    df = df.drop(columns=drop_cols)

    # Drop rows with insufficient history (first 7 days)
    df = df.dropna(subset=['symptom_burden_7d_avg'])

    df.to_csv(output_file, index=False)
    print(f"Preprocessing Complete. Saved to {output_file}. Shape: {df.shape}")
    return df

if __name__ == "__main__":
    preprocess_safephase()
