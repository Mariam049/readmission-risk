# Patient Readmission Risk Prediction

Estimates the chance that a diabetic patient is readmitted to hospital within 30 days of discharge, and explains each prediction in plain language.

**Live app:** https://readmission-risk-dffcrtpktottdbev2hzlfa.streamlit.app

> Demo on public, de-identified data (UCI Diabetes 130-US Hospitals). Not for clinical use.

## Results

| Model | ROC-AUC | PR-AUC |
|---|---|---|
| Logistic Regression | 0.648 | 0.168 |
| XGBoost | 0.649 | 0.177 |
| Random Forest | 0.651 | 0.173 |

PR-AUC baseline is 0.09 (the readmission rate). Flagging the riskiest 20% of patients catches about 39% of readmissions, roughly 2x random. The top 5% have a 28% readmission rate, 3.2x the average.

## What it does

- Cleans data in SQL (DuckDB): one encounter per patient to avoid leakage, excludes deaths and hospice discharges
- Compares Logistic Regression, Random Forest and XGBoost
- Calibrates scores so predicted probabilities match observed rates
- Explains each patient's score with SHAP and a plain-language summary
- Streamlit dashboard: overview, risk by segment, patient lookup, model performance

## Limitations

- Readmission is hard to predict from this data; all models reach about 0.65 ROC-AUC
- The dataset has no dates, so trends are by segment, not over time
- SHAP shows what the model relies on, not what causes readmission
- Not validated for clinical use

## Run locally

    pip install -r requirements.txt
    streamlit run app/app.py

## Stack

Python, SQL (DuckDB), scikit-learn, XGBoost, SHAP, Streamlit, Plotly
