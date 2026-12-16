#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Split the 100,000-image subset into training, validation and test sets.

This reproduces data/splits/{train,val,test}.csv exactly (same images, same order).
It applies the same two random splits as curriculum/datasets/rvlcdip.py:
  1) 80:20 split of the row indices into train+val (80,000) and test (20,000);
  2) 80:20 split of train+val into train (64,000) and val (16,000).
Both use scikit-learn's train_test_split with random_state=42, without stratification.

    python scripts/split_dataset.py --csv data/rvl_cdip_dataset_100k.csv --outdir data/splits_check

The released split files also hold the score, pre_loss and difficulty columns used by the
curriculum; the files written here keep only the columns of the input CSV.
"""
import argparse
import os

import pandas as pd
from sklearn.model_selection import train_test_split


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="data/rvl_cdip_dataset_100k.csv", help="100,000-image subset CSV")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--test-ratio", type=float, default=0.2)
    ap.add_argument("--val-ratio", type=float, default=0.2)
    ap.add_argument("--outdir", default="data/splits_check")
    args = ap.parse_args()

    df = pd.read_csv(args.csv)
    train_idx, test_idx = train_test_split(range(len(df)), test_size=args.test_ratio, random_state=args.seed)
    train_idx, val_idx = train_test_split(train_idx, test_size=args.val_ratio, random_state=args.seed)

    os.makedirs(args.outdir, exist_ok=True)
    for name, idx in [("train", train_idx), ("val", val_idx), ("test", test_idx)]:
        df.iloc[idx].to_csv(os.path.join(args.outdir, f"{name}.csv"), index=False)
        print(f"{name:5s}: {len(idx):,} images")
    print(f"[OK] Saved to {args.outdir}/")


if __name__ == "__main__":
    main()
