import pandas as pd
import numpy as np

# ============================================================
# Reverse-order control for DATIC-CL
#
# Purpose:
#   Start from the exact DATIC-CL training split
#   (train_original_weight.csv) and reverse ONLY the
#   curriculum difficulty ordering:
#
#       easy -> hard
#           to
#       hard -> easy
#
#   All other columns/samples/labels/pre_loss/feature-derived
#   values remain unchanged.
# ============================================================

INPUT_CSV = "data/splits/train_original_weight.csv"
OUTPUT_CSV = "data/splits/train_original_weight_reverse.csv"

df = pd.read_csv(INPUT_CSV)

if "difficulty" not in df.columns:
    raise KeyError(
        f"'difficulty' column not found in {INPUT_CSV}. "
        f"Available columns: {list(df.columns)}"
    )

if df["difficulty"].isna().any():
    raise ValueError("'difficulty' contains NaN values.")

original = df["difficulty"].to_numpy(dtype=np.float64)

# Reverse the difficulty values while preserving the same range.
#
# If Original uses ascending difficulty:
#   low difficulty  = easy
#   high difficulty = hard
#
# then after this transformation, sorting ascending gives
# the exact opposite curriculum order.
dmin = float(original.min())
dmax = float(original.max())

reversed_difficulty = (dmin + dmax) - original

out = df.copy()
out["difficulty"] = reversed_difficulty

# ============================================================
# Sanity checks
# ============================================================

# Same number of samples
assert len(out) == len(df)

# Only difficulty is allowed to change.
for col in df.columns:
    if col == "difficulty":
        continue

    if not df[col].equals(out[col]):
        raise AssertionError(
            f"Unexpected change in column: {col}"
        )

# Verify that ascending order in the new CSV corresponds
# to descending Original difficulty.
orig_desc_idx = np.argsort(-original, kind="stable")
rev_asc_idx = np.argsort(reversed_difficulty, kind="stable")

orig_desc_values = original[orig_desc_idx]
rev_asc_original_values = original[rev_asc_idx]

if not np.allclose(
    orig_desc_values,
    rev_asc_original_values,
    rtol=0,
    atol=1e-12,
):
    raise AssertionError(
        "Reverse-order sanity check failed: "
        "new ascending order is not the reverse of Original."
    )

# Save
out.to_csv(OUTPUT_CSV, index=False)

print("=" * 72)
print("REVISION ORIGINAL-WEIGHT REVERSE COUNTERFACTUAL")
print("=" * 72)

print(f"Input : {INPUT_CSV}")
print(f"Output: {OUTPUT_CSV}")
print(f"Rows  : {len(out):,}")

print(
    f"\nOriginal difficulty range: "
    f"{dmin:.12f} ~ {dmax:.12f}"
)

print(
    f"Reversed difficulty range: "
    f"{out['difficulty'].min():.12f} ~ "
    f"{out['difficulty'].max():.12f}"
)

print("\nOriginal easiest 5:")
print(
    df["difficulty"]
    .nsmallest(5)
    .to_list()
)

print("\nOriginal hardest 5:")
print(
    df["difficulty"]
    .nlargest(5)
    .to_list()
)

print(
    "\nNew Reverse easiest rows "
    "(should be Original hardest samples):"
)

idx = out["difficulty"].nsmallest(5).index

print(
    pd.DataFrame({
        "original_difficulty":
            df.loc[idx, "difficulty"].to_numpy(),
        "reverse_difficulty":
            out.loc[idx, "difficulty"].to_numpy(),
    })
)

print("\nDone.")