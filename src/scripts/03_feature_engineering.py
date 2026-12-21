import pandas as pd
import numpy as np
from tqdm import tqdm
import os
from scipy.stats import skew, kurtosis
from pathlib import Path

# === PATHS ===
BASE_DIR = Path(__file__).resolve().parent

DATA_DIR = BASE_DIR.parent / "data" / "raw"
MASK_PATH = BASE_DIR.parent / "data" / "processed" / "test_real_mask.npy"
OUTPUT_DIR = BASE_DIR.parent / "data" / "processed"

os.makedirs(OUTPUT_DIR, exist_ok=True)

# === Load Data ===
train = pd.read_csv(os.path.join(DATA_DIR, "train.csv"))
test = pd.read_csv(os.path.join(DATA_DIR, "test.csv"))
test_real_mask = np.load(MASK_PATH)

train_ids = train["ID_code"]
test_ids = test["ID_code"]
y_train = train["target"]

X_train = train.drop(columns=["ID_code", "target"]).copy()
X_test = test.drop(columns=["ID_code"]).copy()

features = X_train.columns.tolist()

# === Combine with Real Test Samples ===
X_test_real = X_test[test_real_mask]
X_all_magic = pd.concat([X_train, X_test_real], axis=0).reset_index(drop=True)

# === A. Magic Frequency Encoding ===
print("🔁 Adding frequency count features...")
freq_features_train = []
freq_features_test = []

for col in tqdm(features):
    freq_map = X_all_magic[col].value_counts().to_dict()
    freq_features_train.append(X_train[col].map(freq_map).rename(f"{col}_freq"))
    freq_features_test.append(X_test[col].map(freq_map).rename(f"{col}_freq"))

# === B. Not Unique Replacement (applied to both train and test) ===
print("🔁 Adding not-unique replaced features...")
notunique_features_train = []
notunique_features_test = []

for col in tqdm(features):
    freq = X_all_magic[col].value_counts()
    mean_val = X_all_magic.loc[freq[X_all_magic[col]].values != 1, col].mean()
    
    # For train
    train_freq = X_train[col].map(freq)
    train_col_fixed = X_train[col].copy()
    train_col_fixed[train_freq == 1] = mean_val
    notunique_features_train.append(train_col_fixed.rename(f"{col}_notunique"))

    # For test
    test_freq = X_test[col].map(freq)
    test_col_fixed = X_test[col].copy()
    test_col_fixed[test_freq == 1] = mean_val
    notunique_features_test.append(test_col_fixed.rename(f"{col}_notunique"))

# === C. Row-Level Aggregate Stats ===
def add_row_stats(df, source_features):
    stats = pd.DataFrame({
        "row_sum": df[source_features].sum(axis=1),
        "row_mean": df[source_features].mean(axis=1),
        "row_std": df[source_features].std(axis=1),
        "row_min": df[source_features].min(axis=1),
        "row_max": df[source_features].max(axis=1),
        "row_skew": df[source_features].apply(lambda x: skew(x), axis=1),
        "row_kurtosis": df[source_features].apply(lambda x: kurtosis(x), axis=1),
    }, index=df.index)
    return pd.concat([df, stats], axis=1)

# === Merge All Features ===
print("🔁 Combining all engineered features...")

X_train = pd.concat([X_train] + freq_features_train + notunique_features_train, axis=1)
X_test = pd.concat([X_test] + freq_features_test + notunique_features_test, axis=1)

X_train = add_row_stats(X_train, features)
X_test = add_row_stats(X_test, features)

# === Reattach IDs and Target ===
X_train["ID_code"] = train_ids
X_train["target"] = y_train
X_test["ID_code"] = test_ids

# === Save Final Outputs ===
X_train.to_csv(os.path.join(OUTPUT_DIR, "train_feather2.csv"), index=False)
X_test.to_csv(os.path.join(OUTPUT_DIR, "test_feather2.csv"), index=False)

print("✅ Feature engineering complete.")
print(f"📂 train_feather.csv shape: {X_train.shape}")
print(f"📂 test_feather.csv shape:  {X_test.shape}")