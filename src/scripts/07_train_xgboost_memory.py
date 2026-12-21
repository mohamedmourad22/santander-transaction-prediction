import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
import os
from pathlib import Path
import traceback

print(f"✅ Using XGBoost version: {xgb.__version__}")

# === CONFIGURABLE PATHS ===
BASE_DIR = Path(__file__).resolve().parent

DATA_DIR = BASE_DIR.parent / "data" / "processed"
RAW_DATA_DIR = BASE_DIR.parent / "data" / "raw"

TRAIN_PATH = os.path.join(DATA_DIR, "train_with_pseudo.csv")
TEST_PATH = os.path.join(DATA_DIR, "test_feather2.csv")
SUBMISSION_TEMPLATE = os.path.join(RAW_DATA_DIR, "sample_submission.csv")

OOF_PATH = os.path.join(DATA_DIR, "oof_preds_xgb_memory.npy")
TEST_PRED_PATH = os.path.join(DATA_DIR, "test_preds_xgb_memory.npy")
FINAL_SUB_PATH = os.path.join(DATA_DIR, "final_submission_xgb_memory.csv")

# === Load Data ===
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

print(f"✅ Aligned {len(common_cols)} features for XGBoost training.")

# === Cross-validation Setup ===
n_splits = 10
skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)

oof_preds = np.zeros(len(X))
test_preds = np.zeros(len(X_test))

# === Define base params (GPU attempt first)
gpu_params = {
    "objective": "binary:logistic",
    "eval_metric": "auc",
    "tree_method": "gpu_hist",
    "predictor": "gpu_predictor",
    "learning_rate": 0.01,
    "max_depth": 6,
    "max_bin": 128,
    "subsample": 0.8,
    "colsample_bytree": 0.6,
    "n_estimators": 12000,
    "verbosity": 1,
    "random_state": 42,
}

cpu_params = gpu_params.copy()
cpu_params["tree_method"] = "hist"
cpu_params["predictor"] = "auto"

# === Training Function ===
def train_xgb(params, label="GPU"):
    for fold, (train_idx, valid_idx) in enumerate(skf.split(X, y)):
        print(f"\n📦 Fold {fold+1}/{n_splits} ({label})")
        X_train, X_valid = X.iloc[train_idx], X.iloc[valid_idx]
        y_train, y_valid = y.iloc[train_idx], y.iloc[valid_idx]

        model = xgb.XGBClassifier(**params)

        model.fit(
            X_train, y_train,
            eval_set=[(X_valid, y_valid)],
            early_stopping_rounds=300,
            verbose=200
        )

        oof_preds[valid_idx] = model.predict_proba(X_valid)[:, 1]
        test_preds[:] += model.predict_proba(X_test)[:, 1] / n_splits

# === Try GPU First, fallback to CPU if fails
try:
    train_xgb(gpu_params, label="GPU")
except Exception as e:
    print("\n⚠️ GPU training failed. Falling back to CPU...")
    print(traceback.format_exc())
    test_preds[:] = 0  # Reset test preds before retry
    oof_preds[:] = 0
    train_xgb(cpu_params, label="CPU")

# === Evaluate AUC
cv_score = roc_auc_score(y, oof_preds)
print(f"\n✅ Cross-Validation AUC (XGBoost): {cv_score:.5f}")

# === Save Outputs
np.save(OOF_PATH, oof_preds)
np.save(TEST_PRED_PATH, test_preds)

submission = pd.read_csv(SUBMISSION_TEMPLATE)
submission["target"] = test_preds
submission.to_csv(FINAL_SUB_PATH, index=False)

print(f"\n📤 OOF predictions → {OOF_PATH}")
print(f"📤 Test predictions → {TEST_PRED_PATH}")
print(f"📤 Final submission → {FINAL_SUB_PATH}")