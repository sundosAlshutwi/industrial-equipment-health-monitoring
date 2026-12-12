# 🏭 Industrial Equipment Health Monitoring

An interactive AI-powered dashboard that analyzes IoT sensor data from industrial machinery to **predict equipment failure in real time**.

## Overview
Unexpected machine failures cause costly downtime. This project uses sensor readings (temperature, rotational speed, torque and tool wear) to estimate each machine's failure risk, helping maintenance teams act before a breakdown happens.

- **Dataset:** [AI4I 2020 Predictive Maintenance Dataset](https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset) (UCI) — 10,000 sensor readings
- **Model:** Random Forest Classifier (scikit-learn, 100 trees)
- **Interface:** Streamlit dashboard with live prediction sliders and Plotly charts

## Results (test set, 2,000 samples)
| Metric | Score |
|---|---|
| Accuracy | 98% |
| ROC-AUC | 0.9644 |
| F1-score (failure class) | 0.75 |
| Precision (failure class) | 0.88 |

## How it works
1. **Exploratory data analysis** — failure distribution, sensor trends over time, correlations.
2. **Preprocessing** — dropped identifiers and failure-mode sub-labels, label-encoded machine type (L / M / H).
3. **Training** — stratified 80/20 train/test split to handle class imbalance (only ~3.4% failures), then a Random Forest Classifier.
4. **Dashboard** — the user adjusts air temperature, process temperature, rotational speed, torque, tool wear and machine type; the app returns the failure probability with a risk gauge (Normal / High risk), plus sensor trend charts, model metrics, feature importance and failure distribution.

## Repository contents
| File | Description |
|---|---|
| `dashboard.py` | Streamlit dashboard |
| `Untitled.ipynb` | EDA, preprocessing, model training and evaluation |
| `ai4i2020.csv` | Dataset |
| `rf_model.pkl` | Trained Random Forest model |
| `label_encoder.pkl` | Fitted label encoder for machine type |

## Run locally
```bash
pip install streamlit pandas numpy scikit-learn plotly
streamlit run dashboard.py
```

## Tech stack
Python · Pandas · NumPy · Scikit-learn · Random Forest · Streamlit · Plotly · Matplotlib · Seaborn
