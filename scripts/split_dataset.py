#!/usr/bin/env python
# -*- coding: utf-8 -*-

import argparse, os
import pandas as pd
from sklearn.model_selection import train_test_split

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True, help="Input CSV path")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--train_ratio", type=float, default=0.8, help="train:test split for the first split")
    ap.add_argument("--val_ratio", type=float, default=0.2, help="val:train split inside the train portion")
    ap.add_argument("--outdir", default="splits")
    args = ap.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    df = pd.read_csv(args.csv)

    # sanity checks
    assert "label" in df.columns, "CSV must contain a 'label' column"
    assert ("newpath_jpg" in df.columns) or ("path" in df.columns), "CSV needs 'newpath_jpg' or 'path'"

    # first split: train/test (stratified)
    train_df, test_df = train_test_split(
        df, test_size=(1 - args.train_ratio), stratify=df["label"], random_state=args.seed
    )

    # second split: train -> train/val (stratified on the first train split)
    train_df, val_df = train_test_split(
        train_df, test_size=args.val_ratio, stratify=train_df["label"], random_state=args.seed
    )

    # reset indices (optional)
    for name, part in [("train", train_df), ("val", val_df), ("test", test_df)]:
        part.reset_index(drop=True, inplace=True)
        part.to_csv(os.path.join(args.outdir, f"{name}.csv"), index=False)

    print(f"[OK] Saved to {args.outdir}/train.csv, {args.outdir}/val.csv, {args.outdir}/test.csv")
    print(train_df["label"].value_counts().sort_index())
    print(val_df["label"].value_counts().sort_index())
    print(test_df["label"].value_counts().sort_index())

if __name__ == "__main__":
    main()
