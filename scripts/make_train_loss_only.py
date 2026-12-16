import pandas as pd
import numpy as np

# ============================================================
# Loss-only control for DATIC-CL
#
# Purpose:
#   Remove the feature_score component entirely and construct
#   curriculum difficulty using ONLY pre_loss.
#
#   This keeps the exact same samples / labels / pre_loss values
#   and changes only the 'difficulty' column.
#
#   The resulting difficulty is the percentile rank of pre_loss,
#   matching the rank-based formulation used in DATIC-CL.
# ============================================================

INPUT_CSV = "data/splits/train.csv"
OUTPUT_CSV = "data/splits/train_loss_only.csv"

df = pd.read_csv(INPUT_CSV)

required_cols = ["pre_loss", "difficulty"]
missing = [c for c in required_cols if c not in df.columns]
if missing:
    raise KeyError(
        f"Missing required columns: {missing}. "
        f"Available columns: {list(df.columns)}"
    )

if df["pre_loss"].isna().any():
    raise ValueError("'pre_loss' contains NaN values.")

out = df.copy()

# Loss-only difficulty:
# higher pre_loss -> harder sample
# percentile rank keeps the same rank-based scale as the main method.
out["difficulty"] = out["pre_loss"].rank(
    pct=True,
    method="average"
)

# -------------------------
# Sanity checks
# -------------------------
assert len(out) == len(df)

# Only 'difficulty' should change.
for col in df.columns:
    if col == "difficulty":
        continue
    if not df[col].equals(out[col]):
        raise AssertionError(f"Unexpected change in column: {col}")

if out["difficulty"].isna().any():
    raise AssertionError("Generated difficulty contains NaN.")

# Verify monotonic relationship:
# sorting by difficulty must be equivalent to sorting by pre_loss,
# except that tied pre_loss values naturally share the same rank.
pre_loss = out["pre_loss"].to_numpy(dtype=np.float64)
difficulty = out["difficulty"].to_numpy(dtype=np.float64)

order = np.argsort(pre_loss, kind="stable")
sorted_difficulty = difficulty[order]

if np.any(np.diff(sorted_difficulty) < -1e-12):
    raise AssertionError(
        "Sanity check failed: difficulty is not monotonic with pre_loss."
    )

out.to_csv(OUTPUT_CSV, index=False)

print(f"Saved: {OUTPUT_CSV}")
print(f"Rows: {len(out):,}")
print(
    f"pre_loss range: "
    f"{out['pre_loss'].min():.12f} ~ {out['pre_loss'].max():.12f}"
)
print(
    f"loss-only difficulty range: "
    f"{out['difficulty'].min():.12f} ~ {out['difficulty'].max():.12f}"
)

print("\nLowest-loss 5 samples:")
print(
    out[["pre_loss", "difficulty"]]
    .sort_values(["pre_loss", "difficulty"])
    .head(5)
    .to_string(index=False)
)

print("\nHighest-loss 5 samples:")
print(
    out[["pre_loss", "difficulty"]]
    .sort_values(["pre_loss", "difficulty"], ascending=False)
    .head(5)
    .to_string(index=False)
)
