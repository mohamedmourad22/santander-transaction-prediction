import pandas as pd
import numpy as np
from tqdm import tqdm
from pathlib import Path

# === Paths ===
BASE_DIR = Path(__file__).resolve().parent
RAW_PATH = BASE_DIR.parent / "data" / "raw"
OUTPUT_PATH = BASE_DIR.parent / "data" / "processed"
VISUALIZATION_PATH = OUTPUT_PATH / "visualization"

# create folders if they don't exist
OUTPUT_PATH.mkdir(parents=True, exist_ok=True)
VISUALIZATION_PATH.mkdir(parents=True, exist_ok=True)

# === Step 1. Load Data ===
print("Loading train and test data...")
train = pd.read_csv(RAW_PATH / "train.csv")
test = pd.read_csv(RAW_PATH / "test.csv")

train_features = train.drop(columns=["ID_code", "target"])
test_features = test.drop(columns=["ID_code"])

combined = pd.concat([train_features, test_features], axis=0).reset_index(drop=True)

# === Step 2. Compute Value Counts for Each Feature ===
print("Calculating value frequencies...")
value_counts = {
    col: combined[col].value_counts()
    for col in tqdm(combined.columns)
}

# === Step 3. Mark Each Test Row as Real or Synthetic ===
print("Checking test rows for uniqueness...")
is_real = []

for idx in tqdm(range(test_features.shape[0])):
    row = test_features.iloc[idx]
    has_unique = any(
        value_counts[col].get(row[col], 0) == 1
        for col in test_features.columns
    )
    is_real.append(has_unique)

is_real = np.array(is_real)

# === Step 4. Save Mask ===
mask_path = OUTPUT_PATH / "test_real_mask.npy"
np.save(mask_path, is_real)

print(f"\n✅ Saved mask to {mask_path}")
print(f"🧪 Real test samples: {np.sum(is_real)}")
print(f"🧪 Synthetic samples: {np.sum(~is_real)}")