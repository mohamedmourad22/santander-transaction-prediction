import pandas as pd
import numpy as np
import os
from pathlib import Path

# === CONFIGURABLE PATHS ===
BASE_DIR = Path(__file__).resolve().parent

DATA_DIR = BASE_DIR.parent / "data" / "processed"
RAW_DATA_DIR = BASE_DIR.parent / "data" / "raw"

TEST_FEATHER_PATH = os.path.join(DATA_DIR, "test_feather2.csv")
TEST_PRED_PATH = os.path.join(DATA_DIR, "test_preds.npy")
TRAIN_FEATHER_PATH = os.path.join(DATA_DIR, "train_feather2.csv")
PSEUDO_TRAIN_PATH = os.path.join(DATA_DIR, "train_with_pseudo.csv")

# === CONFIGURABLE PARAMS ===
N_high = 5000  # pseudo-label as 1
N_low = 3000   # pseudo-label as 0

# === Step 1: Load Data ===
print("📥 Loading files...")
test = pd.read_csv(TEST_FEATHER_PATH)
train = pd.read_csv(TRAIN_FEATHER_PATH)
test_preds = np.load(TEST_PRED_PATH)
print(f"✅ Loaded test set: {test.shape}")
print(f"✅ Loaded train set: {train.shape}")
print(f"✅ Loaded predictions: {test_preds.shape}")

assert len(test_preds) == len(test), "❌ Prediction count mismatch with test set!"

# === Step 2: Sort Predictions ===
print("📊 Sorting predictions...")
sorted_indices = np.argsort(test_preds)
low_indices = sorted_indices[:N_low]
high_indices = sorted_indices[-N_high:]

print(f"🔹 Selected {len(low_indices)} low confidence predictions as class 0")
print(f"🔹 Selected {len(high_indices)} high confidence predictions as class 1")

# === Step 3: Create Pseudo-Labels ===
print("🧪 Creating pseudo-labeled samples...")
pseudo_low = test.iloc[low_indices].copy()
pseudo_low["target"] = 0

pseudo_high = test.iloc[high_indices].copy()
pseudo_high["target"] = 1

pseudo_df = pd.concat([pseudo_low, pseudo_high], axis=0).reset_index(drop=True)
print(f"🧩 Combined pseudo-labeled set shape: {pseudo_df.shape}")

# === Step 4: Combine with True Train Set ===
print("🔗 Appending pseudo-labeled data to original training set...")
train_pseudo = pd.concat([train, pseudo_df], axis=0).reset_index(drop=True)
print(f"📈 Final training set shape after pseudo-labeling: {train_pseudo.shape}")

# === Step 5: Save Output ===
train_pseudo.to_csv(PSEUDO_TRAIN_PATH, index=False)
print(f"✅ Saved pseudo-labeled training set to → {PSEUDO_TRAIN_PATH}")