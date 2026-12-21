import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.decomposition import PCA
import os
from pathlib import Path
# === CONFIGURATION ===
sns.set(style="whitegrid", font_scale=1.1)

BASE_DIR = Path(__file__).resolve().parent

RAW_PATH = BASE_DIR.parent / "data" / "raw"
OUTPUT_PATH = BASE_DIR.parent / "data" / "processed"
VISUALIZATION_PATH = OUTPUT_PATH / "visualization"

os.makedirs(VISUALIZATION_PATH, exist_ok=True)

REPORT_PATH = os.path.join(OUTPUT_PATH, "exploration_report.txt")
report_lines = []

# === Load Raw Data ===
print("📥 Loading raw train and test data...")
train = pd.read_csv(os.path.join(RAW_PATH, "train.csv"))
test = pd.read_csv(os.path.join(RAW_PATH, "test.csv"))

report_lines.append(f"Train shape: {train.shape}")
report_lines.append(f"Test shape: {test.shape}")
report_lines.append(f"Feature columns (sample): {train.columns[2:7].tolist()}")

# === Check for Missing Values ===
missing = train.isnull().sum().sum()
report_lines.append(f"\nMissing values in train: {missing}")

# === Target Class Balance ===
target_counts = train["target"].value_counts()
target_ratio = train["target"].value_counts(normalize=True)
report_lines.append(f"\nTarget class counts:\n{target_counts.to_string()}")
report_lines.append(f"\nTarget class ratio:\n{target_ratio.to_string()}")

plt.figure(figsize=(6, 4))
sns.countplot(x="target", data=train)
plt.title("Target Class Distribution")
plt.savefig(os.path.join(VISUALIZATION_PATH, "target_distribution.png"))
plt.clf()

# === Feature Distribution Histograms (sample)
sample_features = [f"var_{i}" for i in [0, 1, 5, 10, 20]]
train[sample_features].hist(bins=50, figsize=(12, 8))
plt.suptitle("Distributions of Sample Features")
plt.savefig(os.path.join(VISUALIZATION_PATH, "feature_histograms.png"))
plt.clf()

# === Correlation Heatmap ===
corr = train[sample_features].corr()
plt.figure(figsize=(6, 5))
sns.heatmap(corr, annot=True, cmap="coolwarm")
plt.title("Correlation Matrix (Sample Features)")
plt.savefig(os.path.join(VISUALIZATION_PATH, "correlation_matrix.png"))
plt.clf()

# === Unique Value Counts Across Features ===
unique_counts = train.drop(columns=["ID_code", "target"]).nunique()
report_lines.append(f"\nUnique value counts (first 10):\n{unique_counts.head(10).to_string()}")

unique_counts.sort_values().plot(kind='line', figsize=(12, 4))
plt.title("Unique Values per Feature")
plt.xlabel("Feature Index")
plt.ylabel("Number of Unique Values")
plt.grid(True)
plt.savefig(os.path.join(VISUALIZATION_PATH, "unique_counts.png"))
plt.clf()

# === PCA Projection (2D) ===
X = train.drop(columns=["ID_code", "target"]).values
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X)

plt.figure(figsize=(8, 6))
sns.scatterplot(x=X_pca[:, 0], y=X_pca[:, 1], hue=train["target"], alpha=0.3, palette="coolwarm")
plt.title("PCA of Raw Data (2D Projection)")
plt.savefig(os.path.join(VISUALIZATION_PATH, "pca_projection.png"))
plt.clf()

# === Save Report ===
with open(REPORT_PATH, "w") as f:
    f.write("\n".join(report_lines))

print("✅ Raw data exploration complete.")
print(f"📊 Graphs saved in: {VISUALIZATION_PATH}")
print(f"📄 Report saved to: {REPORT_PATH}")
