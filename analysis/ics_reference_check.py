#!/usr/bin/env python
# coding: utf-8
"""
Sensitivity check: ICS class means from all 100,000 sampled images (as used in
the experiments) versus from the 64,000-image training split only.

It recomputes Image Cosine Similarity both ways from the saved ResNet-50
embeddings, rebuilds the DATIC-CL difficulty ranking of the training split with
the fixed weights and the stored auxiliary losses, and reports how much the
training order changes.

Run from E:\\0. CL\\RLCL :
  python ics_reference_check.py

Inputs (defaults)
  img_embeddings.csv                 path + embedding_0..embedding_2047 (100,000 rows)
  combined_features_with_cosine.csv  path, label, four textual features, img_cos_sim
  data/splits/train.csv              training split with newpath_jpg, pre_loss
  data/splits/train_original_weight.csv  difficulty used in the experiments
Output
  ics_reference_check.txt
"""

import argparse
import os

import numpy as np
import pandas as pd
from scipy.stats import kendalltau, spearmanr
from sklearn.preprocessing import MinMaxScaler, StandardScaler

W_FIXED = np.array([5.45181307e-04, 7.04235147e-02, 8.65753411e-03,
                    7.55394259e-01, 1.64979511e-01])
FEATS = ["edge_count", "hog_mean", "glcm_contrast", "glcm_homogeneity", "img_cos_sim"]


def key_of(p):
    return os.path.basename(str(p).replace("\\", "/"))


def difficulty(X, pre_loss, alpha=0.5):
    Xz = StandardScaler().fit_transform(X)
    s = MinMaxScaler().fit_transform((Xz @ W_FIXED).reshape(-1, 1)).ravel()
    return alpha * pd.Series(s).rank(pct=True) + (1 - alpha) * pd.Series(pre_loss).rank(pct=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--emb", default="img_embeddings.csv")
    ap.add_argument("--features", default="combined_features_with_cosine.csv")
    ap.add_argument("--train", default="data/splits/train.csv")
    ap.add_argument("--used", default="data/splits/train_original_weight.csv")
    ap.add_argument("--out", default="ics_reference_check.txt")
    args = ap.parse_args()

    feat = pd.read_csv(args.features)
    feat["_k"] = feat["path"].map(key_of)
    lab = dict(zip(feat["_k"], feat["label"]))
    train = pd.read_csv(args.train)
    train_keys = train["newpath_jpg"].map(key_of)
    train_set = set(train_keys)

    # pass 1: class sums over all images and over training images
    sums_all, n_all, sums_tr, n_tr = {}, {}, {}, {}
    keys, embs = [], []
    for chunk in pd.read_csv(args.emb, chunksize=5000):
        cols = [c for c in chunk.columns if c.startswith("embedding_")]
        E = chunk[cols].to_numpy(dtype=np.float64)
        K = chunk["path"].map(key_of).to_numpy()
        for e, k in zip(E, K):
            c = lab[k]
            sums_all[c] = sums_all.get(c, 0) + e
            n_all[c] = n_all.get(c, 0) + 1
            if k in train_set:
                sums_tr[c] = sums_tr.get(c, 0) + e
                n_tr[c] = n_tr.get(c, 0) + 1
                keys.append(k)
                embs.append(e.astype(np.float32))
        print(f"  read {len(keys):,} training embeddings ...", end="\r")
    E = np.vstack(embs)
    idx = {k: i for i, k in enumerate(keys)}
    E = E[[idx[k] for k in train_keys]]
    y = train_keys.map(lab).to_numpy()

    def ics(sums, n):
        out = np.zeros(len(E))
        for c in np.unique(y):
            m = sums[c] / n[c]
            r = y == c
            out[r] = (E[r] @ m) / (np.linalg.norm(E[r], axis=1) * np.linalg.norm(m))
        return out

    ics_all, ics_tr = ics(sums_all, n_all), ics(sums_tr, n_tr)

    A = feat.set_index("_k").loc[train_keys]
    X_all = A[FEATS].to_numpy(dtype=np.float64)
    stored = X_all[:, 4].copy()
    X_tr = X_all.copy()
    X_tr[:, 4] = ics_tr

    d_used = pd.read_csv(args.used)["difficulty"].to_numpy()
    d_all = difficulty(X_all, train["pre_loss"].to_numpy()).to_numpy()
    d_tr = difficulty(X_tr, train["pre_loss"].to_numpy()).to_numpy()

    def easy_half_overlap(a, b):
        k = len(a) // 2
        return len(set(np.argsort(a)[:k]) & set(np.argsort(b)[:k])) / k

    lines = [
        "ICS class means: all 100,000 sampled images vs 64,000 training images",
        f"recomputed ICS (all) vs stored ICS: max |diff| = {np.max(np.abs(ics_all - stored)):.2e}",
        f"difficulty rebuilt (all) vs difficulty used: max |diff| = {np.max(np.abs(d_all - d_used)):.2e}",
        f"ICS values, all vs train-only: Pearson r = {np.corrcoef(ics_all, ics_tr)[0, 1]:.6f}, "
        f"max |diff| = {np.max(np.abs(ics_all - ics_tr)):.2e}",
        f"training difficulty order, all vs train-only: Spearman rho = {spearmanr(d_all, d_tr).correlation:.6f}, "
        f"Kendall tau = {kendalltau(d_all, d_tr).correlation:.6f}",
        f"overlap of the easiest 50% (first-epoch subset): {100 * easy_half_overlap(d_all, d_tr):.2f}%",
        f"mean |rank change| (percentile points): {100 * np.mean(np.abs(pd.Series(d_all).rank(pct=True) - pd.Series(d_tr).rank(pct=True))):.3f}",
    ]
    with open(args.out, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    print("\n" + "\n".join(lines))


if __name__ == "__main__":
    main()
