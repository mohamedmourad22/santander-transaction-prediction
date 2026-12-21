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

TRAIN_PATH = os.path.join(DATA_DIR, "train_with_pseudo.csv")
TEST_PATH = os.path.join(DATA_DIR, "test_feather2.csv")
SUBMISSION_TEMPLATE = os.path.join(RAW_DATA_DIR, "sample_submission.csv")

OOF_PATH = os.path.join(DATA_DIR, "oof_preds_with_pseudo_300ES.npy")
TEST_PRED_PATH = os.path.join(DATA_DIR, "test_preds_with_pseudo_300ES.npy")
FINAL_SUB_PATH = os.path.join(DATA_DIR, "final_submission_with_pseudo_300ES.csv")

# === Load Data ===
print("📥 Loading training and test data...")
train = pd.read_csv(TRAIN_PATH)
test = pd.read_csv(TEST_PATH)

X = train.drop(columns=["ID_code", "target"])
y = train["target"]
X_test = test.drop(columns=["ID_code"])

# === Align Columns ===
common_cols = list(set(X.columns).intersection(set(X_test.columns)))
common_cols.sort()
X = X[common_cols]
X_test = X_test[common_cols]
print(f"✅ Using {len(common_cols)} common features for training and testing")

# === Cross-Validation Setup ===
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
            early_stopping(stopping_rounds=300),
            log_evaluation(period=200)
        ]
    )

    oof_preds[valid_idx] = model.predict_proba(X_valid)[:, 1]
    test_preds += model.predict_proba(X_test)[:, 1] / n_splits

# === Evaluate AUC ===
cv_score = roc_auc_score(y, oof_preds)
print(f"\n✅ Cross-Validation AUC with pseudo-labeling: {cv_score:.5f}")

# === Save Outputs ===
np.save(OOF_PATH, oof_preds)
np.save(TEST_PRED_PATH, test_preds)

submission = pd.read_csv(SUBMISSION_TEMPLATE)
submission["target"] = test_preds
submission.to_csv(FINAL_SUB_PATH, index=False)

print(f"\n📤 OOF saved → {OOF_PATH}")
print(f"📤 Test predictions saved → {TEST_PRED_PATH}")
print(f"📤 Final submission saved → {FINAL_SUB_PATH}")