import pandas as pd
import numpy as np
import os
from sklearn.preprocessing import StandardScaler, MinMaxScaler

TRAIN_CSV = "data/splits/train.csv"
FEATURE_CSV = "data/combined_features_with_cosine.csv"
OUTPUT_CSV = "data/splits/train_equal_weight.csv"

FEATURE_COLS = [
    "edge_count",
    "hog_mean",
    "glcm_contrast",
    "glcm_homogeneity",
    "img_cos_sim",
]

train_df = pd.read_csv(TRAIN_CSV)
feature_df = pd.read_csv(FEATURE_CSV)

train_df["_filename"] = train_df["newpath_jpg"].astype(str).map(os.path.basename)
feature_df["_filename"] = feature_df["path"].astype(str).map(os.path.basename)

assert train_df["_filename"].is_unique
assert feature_df["_filename"].is_unique

feature_lookup = feature_df.set_index("_filename")
missing = set(train_df["_filename"]) - set(feature_lookup.index)
assert not missing, f"{len(missing)} samples missing from feature CSV"

aligned = feature_lookup.loc[train_df["_filename"]].reset_index()

assert np.array_equal(
    aligned["label"].to_numpy(),
    train_df["label"].to_numpy()
), "Label mismatch"

X = aligned[FEATURE_COLS].to_numpy(dtype=np.float64)

# Equal-weight control: z-score the five features, then weight each by 0.2.
z_scaler = StandardScaler()
X_z = z_scaler.fit_transform(X)

weights = np.full(5, 0.2, dtype=np.float64)
weighted_sum = X_z @ weights

# Aggregate score normalization, consistent with the historical score pipeline.
mm_scaler = MinMaxScaler()
equal_score = mm_scaler.fit_transform(
    weighted_sum.reshape(-1, 1)
).ravel()

out = train_df.drop(columns=["_filename"]).copy()
out["score"] = equal_score

score_rank = out["score"].rank(pct=True, method="average")
loss_rank = out["pre_loss"].rank(pct=True, method="average")

alpha = 0.5
out["difficulty"] = (
    alpha * score_rank
    + (1.0 - alpha) * loss_rank
)

out.to_csv(OUTPUT_CSV, index=False)

print(f"Saved: {OUTPUT_CSV}")
print(f"Rows: {len(out):,}")
print("Weights:", weights.tolist())
print("Score range:", out["score"].min(), out["score"].max())
print("Difficulty range:", out["difficulty"].min(), out["difficulty"].max())

print("\nZ-score fit statistics (training split only):")
for name, mean, std in zip(FEATURE_COLS, z_scaler.mean_, z_scaler.scale_):
    print(f"{name:20s} mean={mean:.8f}, std={std:.8f}")
