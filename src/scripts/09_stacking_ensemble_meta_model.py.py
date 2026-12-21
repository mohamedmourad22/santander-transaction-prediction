import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

# === PATHS ===
BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR.parent / "data" / "processed"
RAW_DATA_DIR = BASE_DIR.parent / "data" / "raw"

# === Load OOF and test predictions ===
oof_lgb = np.load(OUTPUT_DIR / "oof_preds_with_pseudo_300ES.npy")
oof_xgb = np.load(OUTPUT_DIR / "oof_preds_xgb_memory.npy")

test_lgb = np.load(OUTPUT_DIR / "test_preds_with_pseudo_300ES.npy")
test_xgb = np.load(OUTPUT_DIR / "test_preds_xgb_memory.npy")

# === Load training labels ===
train = pd.read_csv(OUTPUT_DIR / "train_with_pseudo.csv")
y = train["target"]

# === Stack predictions ===
X_oof = np.vstack([oof_lgb, oof_xgb]).T
X_test = np.vstack([test_lgb, test_xgb]).T

# === Fit logistic regression on OOF to blend
meta_model = LogisticRegression()
meta_model.fit(X_oof, y)

# === Evaluate blended OOF AUC
oof_blended = meta_model.predict_proba(X_oof)[:, 1]
auc = roc_auc_score(y, oof_blended)
print(f"✅ Meta-model (blended) OOF AUC: {auc:.5f}")

# === Predict test set
test_blended = meta_model.predict_proba(X_test)[:, 1]

# === Create submission
sample_submission = pd.read_csv(RAW_DATA_DIR / "sample_submission.csv")
sample_submission["target"] = test_blended

output_path = OUTPUT_DIR / "final_submission_blended_meta.csv"
sample_submission.to_csv(output_path, index=False)

print(f"📤 Final blended submission saved: {output_path}")