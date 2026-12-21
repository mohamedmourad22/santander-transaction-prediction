# Santander Transaction Prediction ML System

## Overview

This project implements an advanced end-to-end machine learning pipeline for binary classification on the Santander dataset. The goal is to predict target labels using engineered features and advanced ensemble modeling techniques.

The system is designed to improve predictive performance through feature engineering, pseudo-labeling, and multiple ensemble strategies including blending and stacking.

\---

## Key Features

* Data preprocessing and cleaning
* Extensive feature engineering (statistical + frequency-based)
* Detection of synthetic vs real samples
* Pseudo-labeling to leverage unlabeled test data
* Gradient boosting models (LightGBM \& XGBoost)
* Weighted ensemble (blending)
* Stacking ensemble using Logistic Regression as a meta-model

\---

## Tech Stack

* Python
* Pandas, NumPy, SciPy
* Scikit-learn
* LightGBM
* XGBoost
* CatBoost (exploratory experiments)

\---

## Pipeline

1. Data Loading and Preprocessing
2. Synthetic Sample Detection
3. Feature Engineering
4. Pseudo-Label Generation
5. Model Training

   * LightGBM
   * XGBoost
6. Ensemble Methods

   * Weighted Blending (LGBM + XGBoost)
   * Stacking (Logistic Regression meta-model)
7. Evaluation and Submission Generation

\---

## Results

Achieved a **ROC-AUC score of 0.915** using ensemble models with pseudo-labeling, outperforming single-model baselines.

Further improvements were obtained using stacking (meta-model), demonstrating enhanced generalization performance.

\---

## Project Structure

```
src/
├── data/
│   ├── raw/
│   └── processed/
├── notebooks/
├── outputs/
│   ├── predictions/
│   └── submissions/
├── scripts/
│   ├── 01\_visualization.py
│   ├── 02\_detect\_fake\_samples.py
│   ├── 03\_feature\_engineering.py
│   ├── 04\_pseudo\_labeling.py
│   ├── 05\_train\_lightgbm.py
│   ├── 06\_train\_lightgbm\_with\_pseudo.py
│   ├── 07\_train\_xgboost\_memory.py
│   ├── 08\_weighted\_ensemble\_lgbm\_xgboost.py
│   ├── 09\_stacking\_ensemble\_meta\_model.py
```

\---

## How to Run

```bash
pip install -r requirements.txt

# Step 1: Feature engineering
python src/scripts/03\_feature\_engineering.py

# Step 2: Generate pseudo-labels
python src/scripts/04\_pseudo\_labeling.py

# Step 3: Train models
python src/scripts/05\_train\_lightgbm.py
python src/scripts/07\_train\_xgboost\_memory.py

# Step 4: Ensemble
python src/scripts/08\_weighted\_ensemble\_lgbm\_xgboost.py
python src/scripts/09\_stacking\_ensemble\_meta\_model.py
```

\---

## Dataset

Dataset available on Kaggle:
https://www.kaggle.com/c/santander-customer-transaction-prediction

Place files in:

```
data/raw/
```

\---

## Future Improvements

* Add experiment tracking (MLflow)
* Hyperparameter optimization (Optuna)
* Deploy model as an API (FastAPI)
* Add pipeline orchestration (Airflow / Prefect)

\---

## Author

Mohamed Mourad Abdellattif
AI Engineer

