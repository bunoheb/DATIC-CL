# Random-order control: replaces the difficulty column with uniform random
# values so that the curriculum order is random while samples, labels and
# pacing stay unchanged.
#   python scripts/make_train_random.py          -> train_random.csv      (Random order 1, seed 2026)
#   python scripts/make_train_random.py 1001     -> train_random_1001.csv (Random order 2)
#   python scripts/make_train_random.py 2002     -> train_random_2002.csv (Random order 3)
import sys

import pandas as pd
import numpy as np

INPUT_CSV = "data/splits/train.csv"
RANDOM_ORDER_SEED = int(sys.argv[1]) if len(sys.argv) > 1 else 2026
OUTPUT_CSV = ("data/splits/train_random.csv" if RANDOM_ORDER_SEED == 2026
              else f"data/splits/train_random_{RANDOM_ORDER_SEED}.csv")

df = pd.read_csv(INPUT_CSV)

if "difficulty" not in df.columns:
    raise KeyError(
        f"'difficulty' column not found. "
        f"Available columns: {list(df.columns)}"
    )

rng = np.random.default_rng(RANDOM_ORDER_SEED)

# uniform random scores in [0, 1)
random_difficulty = rng.random(len(df))

out = df.copy()
out["difficulty"] = random_difficulty

# all other columns must be unchanged
for col in df.columns:
    if col == "difficulty":
        continue
    assert df[col].equals(out[col]), f"Unexpected change in column: {col}"

out.to_csv(OUTPUT_CSV, index=False)

print(f"Saved: {OUTPUT_CSV}")
print(f"Rows: {len(out):,}")
print(
    f"Random difficulty range: "
    f"{out['difficulty'].min():.6f} ~ {out['difficulty'].max():.6f}"
)