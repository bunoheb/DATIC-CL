#!/usr/bin/env python
# coding: utf-8
"""
DATIC-CL difficulty-ranking pipeline (Methods, Stages 1-4)

This script reproduces the difficulty ranking used for the DATIC-CL
experiments reported in the paper.

Inputs
  --data-csv   the 100,000-image sampled RVL-CDIP set (columns: newpath_jpg, label)
  --train-csv  the 64,000-image training split (column: newpath_jpg)
  --path-col   name of the image-path column (default newpath_jpg)
               Splits are released in data/splits/ (train.csv, val.csv, test.csv).

Steps
  (1) Textual image features for every sampled image (grayscale 224x224 JPEG copies)
        EC  Canny edge-pixel count (thresholds 100/200)
        HM  HOG mean (8 orientations, 16x16-pixel cells, 1x1-cell blocks)
        GC  GLCM contrast  (distance 1, angle 0, 256 levels, symmetric, normed)
        GH  GLCM homogeneity (same GLCM)
  (2) ResNet-50 (ImageNet, Keras) global-average-pooled 2,048-D embeddings
  (3) Image Cosine Similarity (ICS): cosine similarity between each embedding and
      the mean embedding of its class. In the reported experiments the class means
      were computed over the 100,000 sampled images (--ics-reference all).
  (4) Auxiliary loss: ImageNet ResNet-18 whose final layer is replaced by an untrained
      16-class layer; evaluation mode, no gradients, no fine-tuning; per-sample
      cross-entropy for the training split.
  (5) Difficulty for the training split:
        - z-score all five features with training-split statistics
        - weighted sum with the fixed weight vector W_FIXED, min-max to [0, 1]
          -> feature score
        - difficulty = a_mix * pct_rank(feature score) + (1 - a_mix) * pct_rank(aux loss)
          with a_mix = 0.5 by default (0.25 / 0.75 in the sensitivity analysis)

Fixed weight vector
  W_FIXED was obtained once by a random search (--search-weights reproduces the
  procedure): 10,000 candidates drawn from a symmetric Dirichlet([1,1,1,1,1]),
  each scored by the mean squared error between the weighted sum of the
  unstandardized features of the 100,000 sampled images and a target vector drawn
  uniformly from [0, 1). No labels, predictions or accuracies were used. The
  original search was not seeded, so a new search will not return W_FIXED exactly;
  the reported experiments use W_FIXED below.

Outputs (in --out-dir, default data/)
  textual_image_features.csv, img_embeddings.npy / img_embedding_paths.csv,
  ics.csv, aux_loss_train.csv, train_difficulty.csv
"""

import argparse
import gc
import json
import os
import warnings

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm

FEATURE_COLS = ["edge_count", "hog_mean", "glcm_contrast", "glcm_homogeneity", "img_cos_sim"]

# Fixed weight vector used in all reported DATIC-CL experiments (EC, HM, GC, GH, ICS)
W_FIXED = np.array([
    5.45181307e-04,
    7.04235147e-02,
    8.65753411e-03,
    7.55394259e-01,
    1.64979511e-01,
], dtype=np.float64)

N_CLASSES = 16


# ---------------------------------------------------------------- utils
def ensure_dir(p):
    if p:
        os.makedirs(p, exist_ok=True)


def to_abs_path(base_dir, p):
    p = str(p)
    if not os.path.isabs(p):
        p = os.path.join(base_dir, p.lstrip("/\\"))
    return os.path.normpath(p)


def key_of(p):
    """Join key for paths written with different separators or roots."""
    return os.path.basename(str(p).replace("\\", "/"))


# ------------------------------------------------- (1) textual image features
def extract_textual_features(df, base_dir):
    import cv2
    from skimage.feature import hog
    from skimage.feature.texture import graycomatrix, graycoprops

    rows = []
    for p in tqdm(df["path"], desc="(1) textual image features"):
        img = np.array(Image.open(to_abs_path(base_dir, p)).convert("L")).astype(np.uint8)
        ec = int(np.sum(cv2.Canny(img, 100, 200) > 0))
        hm = float(np.mean(hog(img, orientations=8, pixels_per_cell=(16, 16),
                               cells_per_block=(1, 1), visualize=False, feature_vector=True)))
        g = graycomatrix(img, distances=[1], angles=[0], levels=256, symmetric=True, normed=True)
        rows.append((ec, hm, float(graycoprops(g, "contrast")[0, 0]),
                     float(graycoprops(g, "homogeneity")[0, 0])))
    out = df[["path", "label"]].copy()
    out[["edge_count", "hog_mean", "glcm_contrast", "glcm_homogeneity"]] = np.array(rows)
    return out


# ------------------------------------------------- (2) ResNet-50 embeddings
def extract_embeddings(df, base_dir):
    import tensorflow as tf
    try:  # run TensorFlow on CPU without hiding the GPU from PyTorch
        tf.config.set_visible_devices([], "GPU")
    except Exception:
        pass
    from tensorflow.keras.applications.resnet50 import ResNet50
    from tensorflow.keras.layers import GlobalAveragePooling2D
    from tensorflow.keras.models import Model

    base = ResNet50(weights="imagenet", include_top=False)
    model = Model(inputs=base.input, outputs=GlobalAveragePooling2D()(base.output))
    embs = np.zeros((len(df), 2048), dtype=np.float32)
    for i, p in enumerate(tqdm(df["path"], desc="(2) ResNet-50 embeddings")):
        img = Image.open(to_abs_path(base_dir, p)).convert("RGB").resize((224, 224))
        # as in the original extraction: RGB pixel values scaled to [0, 1]
        x = np.expand_dims(np.array(img, dtype=np.float32) / 255.0, 0)
        embs[i] = model.predict(x, verbose=0).flatten()
    del model, base
    gc.collect()
    return embs


# ------------------------------------------------- (3) image cosine similarity
def image_cosine_similarity(embs, labels, reference_mask):
    """Cosine similarity to the class mean computed over rows where reference_mask is True."""
    labels = np.asarray(labels)
    sims = np.zeros(len(embs), dtype=np.float64)
    for c in np.unique(labels):
        ref = embs[(labels == c) & reference_mask]
        mean = ref.mean(axis=0)
        idx = np.where(labels == c)[0]
        num = embs[idx] @ mean
        den = np.linalg.norm(embs[idx], axis=1) * np.linalg.norm(mean)
        sims[idx] = num / np.maximum(den, 1e-12)
    return sims


# ------------------------------------------------- (4) auxiliary loss
def auxiliary_loss(df, base_dir, seed, batch_size=32):
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, Dataset
    from torchvision import transforms
    from torchvision.models import resnet18, ResNet18_Weights

    tfm = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.Grayscale(num_output_channels=3),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])

    class DS(Dataset):
        def __len__(self):
            return len(df)

        def __getitem__(self, i):
            r = df.iloc[i]
            img = Image.open(to_abs_path(base_dir, r["path"])).convert("RGB")
            return tfm(img), int(r["label"])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(seed)  # initializes the replaced (untrained) 16-class layer
    model = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
    model.fc = nn.Linear(model.fc.in_features, N_CLASSES)
    model = model.to(device).eval()
    crit = nn.CrossEntropyLoss(reduction="none")

    losses = []
    with torch.no_grad():
        for x, y in tqdm(DataLoader(DS(), batch_size=batch_size, shuffle=False, num_workers=0),
                         desc="(4) auxiliary loss"):
            losses.append(crit(model(x.to(device)), y.to(device).long()).cpu().numpy())
    return np.concatenate(losses)


# ------------------------------------------------- weight search (documentation)
def search_weights(X_unstandardized, n_candidates=10000, seed=None):
    """Random search used once to obtain W_FIXED (see module docstring)."""
    from sklearn.metrics import mean_squared_error
    rng = np.random.default_rng(seed)
    target = rng.random(X_unstandardized.shape[0])
    best_w, best = None, float("inf")
    for _ in range(n_candidates):
        w = rng.dirichlet([1.0] * X_unstandardized.shape[1])
        s = mean_squared_error(target, X_unstandardized @ w)
        if s < best:
            best, best_w = s, w
    return best_w, best


# ------------------------------------------------- (5) difficulty
def difficulty_for_train(train_feat, aux_loss, weights, alpha_mix):
    from sklearn.preprocessing import MinMaxScaler, StandardScaler
    X = train_feat[FEATURE_COLS].to_numpy(dtype=np.float64)
    Xz = StandardScaler().fit_transform(X)                       # training-split statistics
    score = MinMaxScaler().fit_transform((Xz @ weights).reshape(-1, 1)).ravel()
    out = train_feat[["path", "label"]].copy()
    out["score"] = score
    out["pre_loss"] = aux_loss
    out["difficulty"] = (alpha_mix * out["score"].rank(pct=True, method="average")
                         + (1.0 - alpha_mix) * out["pre_loss"].rank(pct=True, method="average"))
    return out


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-csv", required=True, help="100,000-image sampled set (path, label)")
    ap.add_argument("--train-csv", required=True, help="64,000-image training split (path)")
    ap.add_argument("--base-dir", default="", help="root for relative image paths")
    ap.add_argument("--path-col", default="newpath_jpg",
                    help="image-path column in both CSVs (released splits use newpath_jpg)")
    ap.add_argument("--out-dir", default="data")
    ap.add_argument("--alpha-mix", type=float, default=0.5)
    ap.add_argument("--ics-reference", choices=["all", "train"], default="all",
                    help="images used for ICS class means; 'all' reproduces the paper")
    ap.add_argument("--search-weights", action="store_true",
                    help="re-run the weight search instead of using W_FIXED")
    ap.add_argument("--seed", type=int, default=42, help="seed for the auxiliary head and the search")
    args = ap.parse_args()
    ensure_dir(args.out_dir)

    data = pd.read_csv(args.data_csv)
    train = pd.read_csv(args.train_csv)
    for frame in (data, train):
        if args.path_col != "path":
            frame["path"] = frame[args.path_col]
    data = data[["path", "label"]].reset_index(drop=True)
    data["_key"] = data["path"].map(key_of)
    train_keys = set(train["path"].map(key_of))
    assert data["_key"].is_unique, "image file names must be unique"
    in_train = data["_key"].isin(train_keys).to_numpy()
    print(f"[info] sampled images: {len(data):,}; training split: {in_train.sum():,}")

    # (1) features
    feat = extract_textual_features(data, args.base_dir)
    feat.to_csv(os.path.join(args.out_dir, "textual_image_features.csv"), index=False)

    # (2)-(3) embeddings and ICS
    embs = extract_embeddings(data, args.base_dir)
    np.save(os.path.join(args.out_dir, "img_embeddings.npy"), embs)
    data[["path"]].to_csv(os.path.join(args.out_dir, "img_embedding_paths.csv"), index=False)
    ref_mask = np.ones(len(data), bool) if args.ics_reference == "all" else in_train
    feat["img_cos_sim"] = image_cosine_similarity(embs, data["label"].to_numpy(), ref_mask)
    feat[["path", "label", "img_cos_sim"]].to_csv(os.path.join(args.out_dir, "ics.csv"), index=False)
    del embs
    gc.collect()

    # weights
    if args.search_weights:
        weights, mse = search_weights(feat[FEATURE_COLS].to_numpy(dtype=np.float64), seed=args.seed)
        print(f"[info] searched weights {np.round(weights, 4)} (MSE {mse:.4f})")
    else:
        weights = W_FIXED
    print(f"[info] weights (EC, HM, GC, GH, ICS): {weights.tolist()}")

    # (4) auxiliary loss on the training split
    train_feat = feat[in_train].reset_index(drop=True)
    aux = auxiliary_loss(train_feat, args.base_dir, args.seed)
    train_feat[["path", "label"]].assign(pre_loss=aux).to_csv(
        os.path.join(args.out_dir, "aux_loss_train.csv"), index=False)

    # (5) difficulty
    out = difficulty_for_train(train_feat, aux, weights, args.alpha_mix)
    out_path = os.path.join(args.out_dir, "train_difficulty.csv")
    out.to_csv(out_path, index=False)
    with open(os.path.join(args.out_dir, "difficulty_config.json"), "w") as fh:
        json.dump({"weights": weights.tolist(), "alpha_mix": args.alpha_mix,
                   "ics_reference": args.ics_reference, "seed": args.seed,
                   "n_sampled": int(len(data)), "n_train": int(in_train.sum())}, fh, indent=2)
    print(f"[ok] {out_path} ({len(out):,} rows)")


if __name__ == "__main__":
    main()
