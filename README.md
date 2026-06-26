# SafePhase: A Privacy-Preserving Risk-Aware Workout Recommendation App for Menstrual-Cycle-Sensitive Training

![Flutter](https://img.shields.io/badge/Flutter-%2302569B.svg?style=flat&logo=Flutter&logoColor=white)
![Python](https://img.shields.io/badge/python-3670A0?style=flat&logo=python&logoColor=ffdd54)
![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)

## 📌 Introduction
**SafePhase** is a local-first mobile application designed to bridge the gap between sports science and menstrual health. Traditional workout recommendation systems often follow a "one-size-fits-all" approach, ignoring the significant physiological shifts across the menstrual cycle. 

SafePhase utilizes a **Risk-Aware Recommendation Engine** to calculate the highest safe workout-intensity band (**Low, Moderate, High**) based on daily physiological logs. To ensure user safety, the system implements a calibrated safety score and an **automated 60% confidence abstention rule**, where the model refuses to provide a recommendation if the risk uncertainty is too high.

---

## ✨ Core Features
- **Privacy-First Architecture**: All daily tracking data (cycle dates, symptoms, workload) is processed locally on the device to ensure maximum data sovereignty.
- **Dynamic Daily Logging**: Captures key metrics including Cycle Day, Pain Severity, Fatigue, Sleep Quality, Perceived Recovery, and Borg Exertion.
- **Risk-Aware Modeling**: Goes beyond simple classification by providing a safety-calibrated output that accounts for potential symptom aggravation.
- **Abstention Mechanism**: Built-in safety logic that identifies "High-Uncertainty" days, prompting the user for extra caution rather than providing a low-confidence recommendation.

---

## 🏗 System Architecture
The project is divided into two primary environments:

1.  **Mobile Client (Frontend)**:
    - Built using **Flutter/Dart**.
    - Handles data entry, local storage, and real-time recommendation visualization.
2.  **ML Evaluation Engine (Backend Analysis)**:
    - Built using **Python (scikit-learn, pandas, numpy)**.
    - Used for offline model validation, baseline comparison, and synthetic data generation.

---

## 📂 Repository Structure
```bash
SafePhase/
├── lib/                  # Flutter mobile application source code (Dart)
├── ml_evaluation/        # Python baseline testing scripts and synthetic data pipelines
│   └── safephase_eval.py # Main offline evaluation script
├── assets/               # App icons, images, and configuration files
├── test/                 # Flutter unit and widget tests
└── README.md             # Project documentation
```

---

## 📊 Model Evaluation Pipelines
The core SafePhase model is evaluated using a **6:2:2 Train/Val/Test split** against three distinct baseline systems to answer the research question: *Does a risk-aware model improve prediction accuracy and safety?*

| Baseline | Name | Description |
| :--- | :--- | :--- |
| **Baseline 1** | Generic Recommender | Multinomial Logistic Regression trained strictly on non-cycle features (Duration, Exertion, Sleep). |
| **Baseline 2** | Phase-Only Rule Engine | A static rule-based script mapping intensity directly to cycle days (e.g., Menstrual = Low). |
| **Baseline 3** | Recent-Load Heuristic | A threshold-based engine triggered by 7-day cumulative workload (Duration × Exertion). |

**Primary Metrics:**
- **Macro F1-Score**: To assess balanced classification performance across all intensity bands.
- **Balanced Accuracy**: To handle potential distribution shifts in synthetic symptom data.
- **Brier Score**: To measure the calibration and reliability of the risk-prediction probabilities.

---

## 🚀 Installation & Setup

### Python (ML Evaluation Engine)
1. Navigate to the ML directory:
   ```bash
   cd ml_evaluation
   ```
2. Install dependencies:
   ```bash
   pip install pandas numpy scikit-learn
   ```
3. Run the evaluation script:
   ```bash
   python safephase_eval.py
   ```

### Flutter (Mobile Application)
1. Ensure you have the [Flutter SDK](https://docs.flutter.dev/get-started/install) installed.
2. From the root directory, fetch dependencies:
   ```bash
   flutter pub get
   ```
3. Run the application (ensure an emulator or physical device is connected):
   ```bash
   flutter run
   ```

---

## 📄 License
This project is licensed under the **MIT License**. See the LICENSE file for details.

---
**SafePhase** — *Training with your body, not against it.*
