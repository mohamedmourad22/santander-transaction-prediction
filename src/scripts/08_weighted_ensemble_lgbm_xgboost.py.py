import pandas as pd
from pathlib import Path

# === PATHS ===
BASE_DIR = Path(__file__).resolve().parent

OUTPUT_DIR = BASE_DIR.parent / "data" / "processed"

lgb_path = OUTPUT_DIR / "final_submission_with_pseudo_300ES.csv"
xgb_path = OUTPUT_DIR / "final_submission_xgb_memory.csv"

# === Load Both Submissions ===
lgb = pd.read_csv(lgb_path)
xgb = pd.read_csv(xgb_path)

# === Confirm IDs match ===
assert all(lgb['ID_code'] == xgb['ID_code']), "ID mismatch"

# === Blend Predictions ===
alpha = 0.7
blended = lgb.copy()
blended["target"] = alpha * lgb["target"] + (1 - alpha) * xgb["target"]

# === Save New Submission ===
output_path = OUTPUT_DIR / "final_submission_blend_70_30.csv"
blended.to_csv(output_path, index=False)

print("✅ Blended submission saved:", output_path)