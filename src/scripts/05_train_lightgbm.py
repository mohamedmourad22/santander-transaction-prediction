import pandas as pd
import numpy as np
import os
from pathlib import Path
from lightgbm import LGBMClassifier, early_stopping, log_evaluation
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
import lightgbm

print(f"✅ Using LightGBM version: {lightgbm.__version__}")

# === CONFIGURABLE PATHS ===
BASE_DIR = Path(__file__).resolve().parent

DATA_DIR = BASE_DIR.parent / "data" / "processed"
RAW_DATA_DIR = BASE_DIR.parent / "data" / "raw"
SAVE_DIR = BASE_DIR.parent / "output2"

os.makedirs(SAVE_DIR, exist_ok=True)

TRAIN_PATH = os.path.join(DATA_DIR, "train_feather_new.csv")
TEST_PATH = os.path.join(DATA_DIR, "test_feather_new.csv")
SUBMISSION_TEMPLATE = os.path.join(RAW_DATA_DIR, "sample_submission.csv")

OOF_PATH = os.path.join(SAVE_DIR, "oof_preds_new.npy")
TEST_PRED_PATH = os.path.join(SAVE_DIR, "test_preds_new.npy")
FINAL_SUB_PATH = os.path.join(SAVE_DIR, "final_submission_new.csv")

# === Load Data ===
train = pd.read_csv(TRAIN_PATH)
test = pd.read_csv(TEST_PATH)

X = train.drop(columns=["ID_code", "target"])
y = train["target"]
X_test = test.drop(columns=["ID_code"])

# === Ensure Train/Test Feature Alignment ===
common_cols = list(set(X.columns).intersection(set(X_test.columns)))
common_cols.sort()
X = X[common_cols]
X_test = X_test[common_cols]
print(f"✅ Using {len(common_cols)} common features for training and testing")

# === Stratified K-Fold CV Setup ===
n_splits = 5
skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)

oof_preds = np.zeros(len(X))
test_preds = np.zeros(len(X_test))

# === LightGBM Parameters ===
lgb_params = {
    "learning_rate": 0.01,
    "num_leaves": 64,
    "feature_fraction": 0.7,
    "bagging_fraction": 0.8,
    "bagging_freq": 5,
    "random_state": 42,
    "n_jobs": -1,
    "verbosity": -1,
}

# === Training Loop ===
for fold, (train_idx, valid_idx) in enumerate(skf.split(X, y)):
    print(f"\n📦 Fold {fold+1}/{n_splits}")
    X_train, X_valid = X.iloc[train_idx], X.iloc[valid_idx]
    y_train, y_valid = y.iloc[train_idx], y.iloc[valid_idx]

    model = LGBMClassifier(**lgb_params, n_estimators=10000)

    model.fit(
        X_train, y_train,
        eval_set=[(X_valid, y_valid)],
        eval_metric="auc",
        callbacks=[
            early_stopping(stopping_rounds=100),
            log_evaluation(period=200)
        ]
    )

    oof_preds[valid_idx] = model.predict_proba(X_valid)[:, 1]
    test_preds += model.predict_proba(X_test)[:, 1] / n_splits

# === Evaluate AUC ===
cv_score = roc_auc_score(y, oof_preds)
print(f"\n✅ Cross-Validation AUC: {cv_score:.5f}")

# === Save Predictions ===
np.save(OOF_PATH, oof_preds)
np.save(TEST_PRED_PATH, test_preds)

# === Create and Save Submission ===
submission = pd.read_csv(SUBMISSION_TEMPLATE)
submission["target"] = test_preds
submission.to_csv(FINAL_SUB_PATH, index=False)

print(f"\n📤 OOF predictions saved to → {OOF_PATH}")
print(f"📤 Test predictions saved to → {TEST_PRED_PATH}")
print(f"📤 Final submission saved to → {FINAL_SUB_PATH}")