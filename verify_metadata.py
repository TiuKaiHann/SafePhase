import pandas as pd
import json

files_to_check = {
    'dataset/hormones_and_selfreport.csv': ['phase', 'flow_volume', 'fatigue', 'cramps'],
    'dataset/subject-info.csv': ['self_report_menstrual_health_literacy'],
    'dataset/exercise.csv': ['activityname', 'logtype'],
}

results = {}

for file, cols in files_to_check.items():
    try:
        df = pd.read_csv(file)
        file_results = {}
        for col in cols:
            if col in df.columns:
                file_results[col] = df[col].unique().tolist()
            else:
                file_results[col] = "MISSING"
        results[file] = file_results
    except Exception as e:
        results[file] = str(e)

print(json.dumps(results, indent=2))
