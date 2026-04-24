# AI-Based Intrusion Detection and Prevention System (IDPS)
## Module: Data Collection & Preprocessing

This repository contains the data pipeline for the IDPS project. The goal is to transform raw network traffic logs (Snort alerts) and benchmark datasets (NSL-KDD) into a clean, normalized format that an AI model (Random Forest) can use for classification.

---

## 🛠️ Work Completed

1.  **Environment Setup**: Installed necessary libraries (`pandas`, `numpy`, `scikit-learn`, `joblib`).
2.  **Dataset Acquisition**: Downloaded and integrated the **NSL-KDD** benchmark dataset for model training and evaluation.
3.  **Pipeline Development**:
    *   Developed a batch processor for Snort logs.
    *   Developed a specialized processor for the NSL-KDD dataset.
    *   Implemented feature engineering (IP-to-Int, Protocol Encoding, Time Extraction).
    *   Implemented data normalization using `MinMaxScaler`.
4.  **Live Inference Prep**: Created a script to demonstrate real-time data transformation for incoming alerts.
5.  **Documentation**: Detailed the data formatting and project structure.

---

## 📁 File Directory & Descriptions

### 🚀 Processing Scripts
*   **`snort_processor.py`**: Processes raw Snort CSV logs. Handles cleaning, hex-to-int conversion, and normalization.
*   **`nsl_kdd_processor.py`**: Processes the NSL-KDD dataset. Performs one-hot encoding on categorical features and binary label mapping.
*   **`live_inference.py`**: A template for the live system. It takes a raw alert dictionary and returns a normalized vector for the model.

### 📊 Processed Data (Ready for AI)
*   **`processed_nsl_kdd_train.csv`**: The final training dataset (125,973 samples).
*   **`processed_nsl_kdd_test.csv`**: The final test dataset (22,544 samples) for accuracy verification.

### 🧠 Model Artifacts
*   **`nsl_kdd_scaler.pkl`**: The fitted `MinMaxScaler` object. **Do not delete.** This is required at runtime to ensure live data is scaled correctly.
*   **`nsl_kdd_features.pkl`**: The exact list and order of columns used during training. Required to ensure the model receives features in the correct sequence.

### 📝 Documentation
*   **`README.md`**: Project overview and file guide (this file).
*   **`DATA_FORMAT.md`**: Technical breakdown of how data is transformed and normalized.
*   **`plan.md`**: The original project roadmap and technical requirements.

---

## 🚦 How to Use

### 1. Training the Model
Use `processed_nsl_kdd_train.csv` as the input for your Scikit-Learn Random Forest classifier.
```python
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

df = pd.read_csv('processed_nsl_kdd_train.csv')
X = df.drop(columns=['target_label'])
y = df['target_label']

model = RandomForestClassifier()
model.fit(X, y)
```

### 2. Live Deployment
When a new alert arrives from Snort, use the logic in `live_inference.py` to prepare the data before calling `model.predict()`.

---
**Contributors:** 23k-0522 Lintah Farhan · 23k-0925 Momina Naeem · 23k-0548 M. Taaha
