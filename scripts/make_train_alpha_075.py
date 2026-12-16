import os
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler, MinMaxScaler

TRAIN_CSV = "data/splits/train.csv"
OUTPUT_CSV = "data/splits/train_alpha_075.csv"

FEATURE_COLS = [
    "edge_count",
    "hog_mean",
    "glcm_contrast",
    "glcm_homogeneity",
    "img_cos_sim",
]

ORIGINAL_WEIGHTS = np.array([
    5.45181307e-04,
    7.04235147e-02,
    8.65753411e-03,
    7.55394259e-01,
    1.64979511e-01,
], dtype=np.float64)

ALPHA = 0.75


def load_raw_features():
    # 1) Preferred: same pre-merged file used by the old equal-weight script
    merged_candidates = [
        "data/combined_features_with_cosine.csv",
        "combined_features_with_cosine.csv",
    ]
    for p in merged_candidates:
        if os.path.exists(p):
            print(f"[feature source] {p}")
            df = pd.read_csv(p)
            if "cosine_similarity" in df.columns and "img_cos_sim" not in df.columns:
                df = df.rename(columns={"cosine_similarity": "img_cos_sim"})
            return df

    # 2) Fallback: reconstruct the same raw feature table from files used
    #    by preprocessing_ablation_new.py
    textual_candidates = [
        "data/new_textual_image_features.csv",
        "new_textual_image_features.csv",
    ]
    cosine_candidates = [
        "data/new_img_embeddings_with_cosine.csv",
        "new_img_embeddings_with_cosine.csv",
    ]

    textual_path = next((p for p in textual_candidates if os.path.exists(p)), None)
    cosine_path = next((p for p in cosine_candidates if os.path.exists(p)), None)

    if textual_path is None or cosine_path is None:
        raise FileNotFoundError(
            "\nRaw feature files were not found.\n"
            "Need either:\n"
            "  - data/combined_features_with_cosine.csv\n"
            "or BOTH:\n"
            "  - data/new_textual_image_features.csv\n"
            "  - data/new_img_embeddings_with_cosine.csv\n"
        )

    print(f"[feature source] textual: {textual_path}")
    print(f"[feature source] cosine : {cosine_path}")

    tdf = pd.read_csv(textual_path)
    cdf = pd.read_csv(cosine_path)

    if "img_cos_sim" in cdf.columns:
        cdf = cdf[["path", "img_cos_sim"]]
    elif "cosine_similarity" in cdf.columns:
        cdf = cdf[["path", "cosine_similarity"]].rename(
            columns={"cosine_similarity": "img_cos_sim"}
        )
    else:
        raise KeyError(
            "Cosine file has neither 'img_cos_sim' nor 'cosine_similarity'."
        )

    needed_textual = [
        "path", "label",
        "edge_count", "hog_mean",
        "glcm_contrast", "glcm_homogeneity"
    ]
    missing = [c for c in needed_textual if c not in tdf.columns]
    if missing:
        raise KeyError(f"Textual feature file missing columns: {missing}")

    df = tdf[needed_textual].merge(cdf, on="path", how="left")
    return df


train_df = pd.read_csv(TRAIN_CSV)
feature_df = load_raw_features()

required_train = {"newpath_jpg", "label", "pre_loss"}
missing_train = required_train - set(train_df.columns)
if missing_train:
    raise KeyError(f"train.csv missing columns: {sorted(missing_train)}")

required_features = {"path", "label", *FEATURE_COLS}
missing_features = required_features - set(feature_df.columns)
if missing_features:
    raise KeyError(f"Feature table missing columns: {sorted(missing_features)}")

# Align by basename exactly like the equal-weight script.
train_df["_filename"] = train_df["newpath_jpg"].astype(str).map(os.path.basename)
feature_df["_filename"] = feature_df["path"].astype(str).map(os.path.basename)

if not train_df["_filename"].is_unique:
    raise ValueError("Duplicate basename in train split.")
if not feature_df["_filename"].is_unique:
    raise ValueError("Duplicate basename in feature table.")

feature_lookup = feature_df.set_index("_filename")
missing = set(train_df["_filename"]) - set(feature_lookup.index)
if missing:
    raise ValueError(f"{len(missing)} training samples are missing from feature table.")

aligned = feature_lookup.loc[train_df["_filename"]].reset_index()

if not np.array_equal(
    aligned["label"].to_numpy(),
    train_df["label"].to_numpy()
):
    raise AssertionError("Label mismatch after alignment.")

X = aligned[FEATURE_COLS].to_numpy(dtype=np.float64)

if not np.isfinite(X).all():
    raise ValueError("Feature matrix contains NaN/inf.")

# Same scale control as equal-weight: fit Z-score on this 64k train split only.
z_scaler = StandardScaler()
X_z = z_scaler.fit_transform(X)

# Original published weights.
weighted_sum = X_z @ ORIGINAL_WEIGHTS

# Same aggregate MinMax step as equal-weight.
mm = MinMaxScaler()
score = mm.fit_transform(weighted_sum.reshape(-1, 1)).ravel()

out = train_df.drop(columns=["_filename"]).copy()
out["score"] = score

score_rank = out["score"].rank(pct=True, method="average")
loss_rank = out["pre_loss"].rank(pct=True, method="average")
out["difficulty"] = ALPHA * score_rank + (1.0 - ALPHA) * loss_rank

out.to_csv(OUTPUT_CSV, index=False)

print("\n" + "=" * 72)
print("ORIGINAL-WEIGHT ALPHA=0.75 TRAIN CSV CREATED")
print("=" * 72)
print(f"Saved: {OUTPUT_CSV}")
print(f"Rows: {len(out):,}")
print("Weights:", ORIGINAL_WEIGHTS.tolist())
print(f"score range      : {out['score'].min():.12f} ~ {out['score'].max():.12f}")
print(f"difficulty range : {out['difficulty'].min():.12f} ~ {out['difficulty'].max():.12f}")

# Optional check against the previously generated equal-weight file.
equal_path = "data/splits/train_equal_weight.csv"
if os.path.exists(equal_path):
    try:
        eq = pd.read_csv(equal_path)
        if len(eq) == len(out) and "pre_loss" in eq.columns:
            same_pre_loss = np.allclose(
                eq["pre_loss"].to_numpy(dtype=float),
                out["pre_loss"].to_numpy(dtype=float),
                rtol=0, atol=1e-12
            )
            print(f"\nExisting equal-weight file found: {equal_path}")
            print(f"Same row count / pre_loss ordering: {same_pre_loss}")
            if not same_pre_loss:
                print(
                    "[WARNING] Existing equal-weight CSV was built from a different "
                    "row order or pre_loss lineage. Rebuild equal-weight before direct comparison."
                )
    except Exception as e:
        print(f"\n[warning] Could not inspect existing equal-weight CSV: {e}")

print("\n[OK] Done.")
