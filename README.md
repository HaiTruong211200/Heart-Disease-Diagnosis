# ❤️ Heart Disease Diagnosis

## Overview

This project aims to **diagnose heart disease** using the **Cleveland Heart Disease dataset** from the UCI Machine Learning Repository. It is the **second part** of a two-phase project that expands upon traditional ML models by introducing **advanced ensemble learning techniques** and a **Streamlit-based UI demo**.

The project explores and compares several ensemble models — **Random Forest**, **AdaBoost**, **Gradient Boosting**, and **XGBoost** — to enhance prediction performance and interpretability.

---

## Dataset

- **Source:** [Cleveland Heart Disease Dataset](https://archive.ics.uci.edu/ml/datasets/heart+Disease)
- **Samples:** 303 patients
- **Features:** 13 attributes such as:
  - `age`, `sex`, `cp` (chest pain type)
  - `trestbps` (resting blood pressure)
  - `chol` (serum cholesterol)
  - `thalach` (max heart rate achieved)
  - `oldpeak` (ST depression induced by exercise)
  - `slope`, `ca`, `thal`
- **Target:** Binary variable (`1` = disease, `0` = healthy)

Data is split into:

- **Train (70%)**
- **Validation (15%)**
- **Test (15%)**

---

## Feature Engineering & Selection

To improve model generalization:

1. **Feature Engineering (FE):**
   - Added ratio-based features such as:
     - `chol_per_age`, `bps_per_age`, `hr_ratio`
   - Binned continuous features (e.g. `age_bin`)
2. **Decision Tree–based feature selection:**
   - Extracted top 10 most influential features.
3. **Mutual Information filtering:**
   - Selected features most correlated with the target variable.

Generated datasets:

- `raw_train.csv`, `fe_train.csv`
- `dt_train.csv`, `fe_dt_train.csv`

---

## Models Implemented

| Model                 | Description                                                     | Category          |
| --------------------- | --------------------------------------------------------------- | ----------------- |
| **Random Forest**     | Bagging ensemble of decision trees                              | Bagging           |
| **AdaBoost**          | Sequential boosting using weak learners                         | Boosting          |
| **Gradient Boosting** | Iteratively corrects residuals                                  | Boosting          |
| **XGBoost**           | Optimized gradient boosting with regularization and GPU support | Advanced Boosting |

All models are optimized using **cross-validation** to select the best `n_estimators`.

---

## Performance Summary

| Model                 | Validation Accuracy | Test Accuracy |
| --------------------- | ------------------- | ------------- |
| **Decision Tree**     | 0.93                | 0.81          |
| **Random Forest**     | **0.97**            | **0.93**      |
| **AdaBoost**          | **0.97**            | 0.93          |
| **Gradient Boosting** | 0.87                | 0.93          |
| **XGBoost**           | 0.93                | 0.90          |

**Highest accuracy achieved:** 97% with Random Forest and AdaBoost.

---

## Streamlit Web App

### Features

- Interactive web interface for real-time prediction
- Displays disease likelihood probability and model confidence
- Clean, medical-style dashboard design

### Run Locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

### Demo:

You can see a demo app here: [Heart Disease Diagnosis](https://archive.ics.uci.edu/ml/datasets/heart+Disease)
