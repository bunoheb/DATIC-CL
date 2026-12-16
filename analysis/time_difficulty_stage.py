#!/usr/bin/env python
# coding: utf-8
"""
Timing benchmark for the one-time DATIC-CL difficulty-estimation stage.

It re-runs the steps of preprocessing.py on a random sample of training
images and extrapolates to the full 64,000-image training split:

  (1) Hand-crafted features  : Canny edge count, HOG mean, GLCM contrast/homogeneity
  (2) ICS embeddings         : TF-Keras ResNet-50 + GAP (2,048-D), one image per predict()
  (3) Cosine similarity      : class-mean embeddings + cosine similarity
  (4) Weight search          : Dirichlet random search (10,000 candidates, as in the experiments)
  (5) Auxiliary loss         : torchvision ResNet-18, replaced 16-class head, eval mode
  (6) Rank fusion            : percentile ranks of feature score and auxiliary loss

Steps (3), (4) and (6) do not depend on image content, so they are timed
directly at full size (N = 64,000) with synthetic arrays of the right shape.

Usage (Windows example):
  python time_difficulty_stage.py --csv data\\train_split.csv --base-dir "E:\\0. CL\\RLCL" --n 2000

The CSV needs a column with image paths (default 'path') and one with
integer labels (default 'label'). Use the 64,000-image training split.

Outputs (in --out-dir, default timing_out):
  timing_results.json   all raw timings and environment details
  timing_summary.txt    readable summary with extrapolated totals
"""

import argparse
import gc
import json
import os
import platform
import sys
import time
from datetime import datetime

import numpy as np
import pandas as pd
from PIL import Image

N_TRAIN_DEFAULT = 64000
N_CLASSES = 16
EMB_DIM = 2048


# ---------------------------------------------------------------- helpers
def to_abs_path(base_dir, p):
    p = str(p)
    if not os.path.isabs(p):
        p = os.path.join(base_dir, p.lstrip("/\\"))
    return os.path.normpath(p)


def now():
    return time.perf_counter()


def summarize(per_item, n_full):
    a = np.asarray(per_item, dtype=float)
    return {
        "n_measured": int(a.size),
        "total_measured_s": float(a.sum()),
        "mean_per_image_ms": float(a.mean() * 1000),
        "median_per_image_ms": float(np.median(a) * 1000),
        "p95_per_image_ms": float(np.percentile(a, 95) * 1000),
        "extrapolated_full_s": float(a.mean() * n_full),
    }


def env_info():
    info = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "processor": platform.processor(),
        "cpu_count": os.cpu_count(),
    }
    for mod in ["numpy", "cv2", "skimage", "sklearn", "PIL"]:
        try:
            m = __import__(mod)
            info[f"{mod}_version"] = getattr(m, "__version__", "?")
        except Exception:
            pass
    return info


# ------------------------------------------- (1) hand-crafted features
def time_handcrafted(paths):
    import cv2
    from skimage.feature import hog
    from skimage.feature.texture import graycomatrix, graycoprops

    per_img, parts = [], {"read": [], "edge": [], "hog": [], "glcm": []}
    for p in paths:
        t0 = now()
        img_np = np.array(Image.open(p).convert("L")).astype(np.uint8)
        t1 = now()
        _ = int(np.sum(cv2.Canny(img_np, 100, 200) > 0))
        t2 = now()
        f = hog(img_np, orientations=8, pixels_per_cell=(16, 16),
                cells_per_block=(1, 1), visualize=False, feature_vector=True)
        _ = float(np.mean(f))
        t3 = now()
        g = graycomatrix(img_np, distances=[1], angles=[0], levels=256,
                         symmetric=True, normed=True)
        _ = float(graycoprops(g, "contrast")[0, 0])
        _ = float(graycoprops(g, "homogeneity")[0, 0])
        t4 = now()
        parts["read"].append(t1 - t0)
        parts["edge"].append(t2 - t1)
        parts["hog"].append(t3 - t2)
        parts["glcm"].append(t4 - t3)
        per_img.append(t4 - t0)
    return per_img, {k: float(np.mean(v) * 1000) for k, v in parts.items()}


# ----------------------------------------------- (2) ICS embeddings (TF)
def time_ics_embeddings(paths, tf_device, warmup):
    import tensorflow as tf
    if tf_device == "cpu":
        try:
            tf.config.set_visible_devices([], "GPU")
        except Exception:
            pass
    from tensorflow.keras.applications.resnet50 import ResNet50
    from tensorflow.keras.layers import GlobalAveragePooling2D
    from tensorflow.keras.models import Model

    t0 = now()
    base = ResNet50(weights="imagenet", include_top=False)
    model = Model(inputs=base.input, outputs=GlobalAveragePooling2D()(base.output))
    load_s = now() - t0

    def embed(p):
        img = Image.open(p).convert("RGB").resize((224, 224))
        # RGB pixel values scaled to [0, 1], as in preprocessing.py
        x = np.expand_dims(np.array(img, dtype=np.float32) / 255.0, axis=0)
        return model.predict(x, verbose=0).flatten()

    for p in paths[:warmup]:           # warm-up calls are not counted
        embed(p)

    per_img = []
    for p in paths:
        t = now()
        e = embed(p)
        per_img.append(now() - t)
    gpus = [d.name for d in tf.config.get_visible_devices("GPU")]
    meta = {"model_load_s": load_s, "tf_version": tf.__version__,
            "tf_visible_gpus": gpus, "emb_dim": int(e.shape[0])}
    del model, base
    gc.collect()
    return per_img, meta


# -------------------------------------------- (5) auxiliary loss (torch)
def time_aux_loss(paths, labels, torch_device, batch_size, warmup_batches):
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, Dataset
    from torchvision import transforms
    from torchvision.models import resnet18
    try:
        from torchvision.models import ResNet18_Weights
        weights = ResNet18_Weights.IMAGENET1K_V1
    except ImportError:
        weights = None

    if torch_device == "auto":
        torch_device = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(torch_device)

    tfm = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.Grayscale(num_output_channels=3),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])

    class DS(Dataset):
        def __len__(self):
            return len(paths)

        def __getitem__(self, i):
            return tfm(Image.open(paths[i]).convert("RGB")), int(labels[i])

    t0 = now()
    model = resnet18(weights=weights) if weights is not None else resnet18(pretrained=True)
    model.fc = nn.Linear(model.fc.in_features, N_CLASSES)
    model = model.to(device).eval()
    crit = nn.CrossEntropyLoss(reduction="none")
    load_s = now() - t0

    def sync():
        if device.type == "cuda":
            torch.cuda.synchronize()

    dl = DataLoader(DS(), batch_size=batch_size, shuffle=False, num_workers=0,
                    pin_memory=(device.type == "cuda"))

    # warm-up pass on the first batches (not counted)
    with torch.no_grad():
        for k, (x, y) in enumerate(dl):
            if k >= warmup_batches:
                break
            crit(model(x.to(device)), y.to(device).long())
    sync()

    batch_times, n_imgs = [], []
    with torch.no_grad():
        it = iter(dl)
        while True:
            t = now()
            try:
                x, y = next(it)            # includes image loading, as in preprocessing.py
            except StopIteration:
                break
            out = model(x.to(device))
            loss = crit(out, y.to(device).long())
            _ = loss.detach().cpu().numpy()
            sync()
            batch_times.append(now() - t)
            n_imgs.append(len(y))
    per_img = []
    for bt, n in zip(batch_times, n_imgs):
        per_img += [bt / n] * n
    meta = {"model_load_s": load_s, "torch_version": torch.__version__,
            "device": str(device), "batch_size": batch_size,
            "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else None}
    del model
    gc.collect()
    return per_img, meta


# ------------------------- (3), (4), (6) full-size steps on synthetic data
def time_full_size_steps(n_full, candidates_list, repeats, seed):
    from sklearn.metrics import mean_squared_error
    from sklearn.metrics.pairwise import cosine_similarity
    from sklearn.preprocessing import MinMaxScaler, StandardScaler

    rng = np.random.default_rng(seed)
    res = {}

    # (3) class means + cosine similarity, implemented as in preprocessing.py
    emb = rng.standard_normal((n_full, EMB_DIM)).astype(np.float32)
    lab = rng.integers(0, N_CLASSES, n_full)
    t = now()
    means = {c: emb[lab == c].mean(axis=0) for c in range(N_CLASSES)}
    sims = [float(cosine_similarity(emb[i:i + 1], means[lab[i]].reshape(1, -1))[0, 0])
            for i in range(n_full)]
    res["cosine_similarity_s"] = now() - t
    del emb, sims
    gc.collect()

    # (4) standardization + Dirichlet search + min-max
    X = rng.standard_normal((n_full, 5))
    target = rng.random(n_full)
    for nc in candidates_list:
        ts = []
        for _ in range(repeats):
            t = now()
            Xs = X.copy()
            Xs[:, :4] = StandardScaler().fit_transform(Xs[:, :4])
            r = np.random.default_rng(42)
            best, best_w = float("inf"), None
            for _k in range(nc):
                w = r.dirichlet([1.0] * 5)
                sc = mean_squared_error(target, Xs @ w)
                if sc < best:
                    best, best_w = sc, w
            _ = MinMaxScaler().fit_transform((Xs @ best_w).reshape(-1, 1))
            ts.append(now() - t)
        res[f"weight_search_{nc}_candidates_s"] = float(np.median(ts))

    # (6) rank fusion
    df = pd.DataFrame({"score": rng.random(n_full), "pre_loss": rng.random(n_full)})
    t = now()
    df["difficulty"] = (df["score"].rank(pct=True) + df["pre_loss"].rank(pct=True)) / 2.0
    res["rank_fusion_s"] = now() - t
    return res


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csv", required=True, help="CSV of the 64,000-image training split")
    ap.add_argument("--base-dir", default="", help="root for relative paths in the CSV")
    ap.add_argument("--path-col", default="path")
    ap.add_argument("--label-col", default="label")
    ap.add_argument("--n", type=int, default=2000, help="images sampled for timing")
    ap.add_argument("--n-full", type=int, default=N_TRAIN_DEFAULT)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--tf-device", choices=["cpu", "auto"], default="cpu",
                    help="cpu = as in preprocessing.py (CUDA_VISIBLE_DEVICES=-1)")
    ap.add_argument("--torch-device", default="cpu",
                    help="cpu = as in preprocessing.py; 'cuda' or 'auto' to also time on GPU")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--warmup", type=int, default=10, help="warm-up images / batches (not counted)")
    ap.add_argument("--skip", nargs="*", default=[],
                    choices=["handcrafted", "ics", "aux", "fullsize"])
    ap.add_argument("--out-dir", default="timing_out")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    df = pd.read_csv(args.csv)
    df = df.sample(n=min(args.n, len(df)), random_state=args.seed).reset_index(drop=True)
    paths = [to_abs_path(args.base_dir, p) for p in df[args.path_col]]
    labels = df[args.label_col].astype(int).tolist()
    missing = [p for p in paths if not os.path.isfile(p)]
    if missing:
        print(f"[error] {len(missing)} files not found, e.g. {missing[:3]}")
        print("        Check --base-dir and --path-col.")
        sys.exit(1)

    results = {"env": env_info(), "args": vars(args), "stages": {}}
    print(f"[info] timing on {len(paths)} images; extrapolating to {args.n_full}")

    if "handcrafted" not in args.skip:
        print("[1/4] hand-crafted features ...")
        per, parts = time_handcrafted(paths)
        results["stages"]["handcrafted"] = {**summarize(per, args.n_full), "component_mean_ms": parts}

    if "ics" not in args.skip:
        print("[2/4] ResNet-50 ICS embeddings (TF) ...")
        per, meta = time_ics_embeddings(paths, args.tf_device, args.warmup)
        results["stages"]["ics_embedding"] = {**summarize(per, args.n_full), **meta}

    if "aux" not in args.skip:
        print("[3/4] ResNet-18 auxiliary loss (torch) ...")
        per, meta = time_aux_loss(paths, labels, args.torch_device, args.batch_size,
                                  max(1, args.warmup // 5))
        results["stages"]["aux_loss"] = {**summarize(per, args.n_full), **meta}

    if "fullsize" not in args.skip:
        print("[4/4] cosine similarity, weight search, rank fusion (full size) ...")
        results["stages"]["full_size"] = time_full_size_steps(args.n_full, [10000], 3, args.seed)

    # ---------------- summary
    st = results["stages"]
    total = 0.0
    lines = [f"DATIC-CL difficulty-stage timing  ({results['env']['timestamp']})",
             f"Sample: {len(paths)} training images, extrapolated to {args.n_full}",
             f"Platform: {results['env']['platform']}, CPU count {results['env']['cpu_count']}",
             ""]
    for key, name in [("handcrafted", "(1) Hand-crafted features (EC, HM, GC, GH)"),
                      ("ics_embedding", "(2) ICS embeddings, ResNet-50 (TF)"),
                      ("aux_loss", "(5) Auxiliary loss, ResNet-18 (torch)")]:
        if key in st:
            s = st[key]
            total += s["extrapolated_full_s"]
            extra = ""
            if key == "ics_embedding":
                extra = f", TF GPUs visible: {s['tf_visible_gpus'] or 'none (CPU)'}"
            if key == "aux_loss":
                extra = f", device {s['device']}" + (f" ({s['gpu_name']})" if s.get("gpu_name") else "")
            lines.append(f"{name}: {s['mean_per_image_ms']:.1f} ms/image "
                         f"(median {s['median_per_image_ms']:.1f}) -> "
                         f"{s['extrapolated_full_s']:.0f} s for {args.n_full}{extra}")
            if key == "handcrafted":
                c = s["component_mean_ms"]
                lines.append(f"    read {c['read']:.1f} / Canny {c['edge']:.1f} / HOG {c['hog']:.1f} "
                             f"/ GLCM {c['glcm']:.1f} ms per image")
    if "full_size" in st:
        f = st["full_size"]
        for k, v in f.items():
            lines.append(f"{k}: {v:.2f} s (measured at full size)")
        total += f["cosine_similarity_s"] + f["weight_search_10000_candidates_s"] + f["rank_fusion_s"]
    lines += ["",
              f"Estimated one-time difficulty stage (10,000-candidate weight search): {total:.0f} s "
              f"= {total / 60:.1f} min = {total / 3600:.2f} h",
              "Model-loading times are excluded from the per-image figures and listed in the JSON.",
              "Reference: mean 150-epoch training-phase time (Supplementary S8): "
              "DATIC-CL (Root) 19,358.54 s, No-CL 30,386.11 s."]
    if total > 0:
        lines.append(f"One-time stage as % of DATIC-CL (Root) training-phase time: "
                     f"{100 * total / 19358.54:.1f}%")
    summary = "\n".join(lines)

    with open(os.path.join(args.out_dir, "timing_results.json"), "w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=2)
    with open(os.path.join(args.out_dir, "timing_summary.txt"), "w", encoding="utf-8") as fh:
        fh.write(summary + "\n")
    print("\n" + summary)


if __name__ == "__main__":
    main()
