#!/usr/bin/env python
"""
Held-out evaluation of saved DATIC-CL / No-CL / control classifiers on RVL-CDIP
images that were never part of the 100,000-image subset.

The held-out set is the part of the official RVL-CDIP test split (40,000 images) that is
not in the 100,000-image subset (rvl_cdip_dataset_100k.csv). These images were never used
for training, validation, testing, feature extraction or the ACL analyses.

Steps (run from the repository root):

  0) fetch : if the original RVL-CDIP is not on disk, stream the official archive from
             Hugging Face (38.8 GB transfer, about 4 GB written) and keep only the test split
     python analysis/heldout_eval.py fetch
     then use --rvl-root rvl_cdip_partial in step 1

  1) build : list the official test images, check they share no path / file name with
             the 100k subset, convert TIF -> JPEG exactly like the 100k JPEGs and write
             data/heldout/heldout_test.csv
     python analysis/heldout_eval.py build --rvl-root "D:/rvl-cdip" --subset-csv data/rvl_cdip_dataset_100k.csv

  2) cache : decode every held-out JPEG once (Resize 224 + Grayscale) into a uint8 array
     python analysis/heldout_eval.py cache --csv data/heldout/heldout_test.csv

  3) eval  : evaluate the final (epoch-150) checkpoint of every 150-epoch convnet4 run
             under runs/Base and runs/PreCL, on the held-out set AND on the original
             20,000-image test split (sanity check: must reproduce the reported values)
     python analysis/heldout_eval.py cache --csv data/splits/test.csv --out data/heldout/cache_test20k.npy
     python analysis/heldout_eval.py eval --run-list analysis/heldout_runs/final_runs.csv

Output: data/heldout/heldout_results.csv (one row per run; Supplementary S13).
"""
import argparse
import glob
import io
import json
import os
import sys
import time

import numpy as np
import pandas as pd
from PIL import Image

HELD_DIR = "data/heldout"
CLASSES = ["letter", "form", "email", "handwritten", "advertisement",
           "scientific report", "scientific publication", "specification",
           "file folder", "news article", "budget", "invoice", "presentation",
           "questionnaire", "resume", "memo"]


# ------------------------------------------------------------------ build
def read_label_file(path):
    rows = []
    with open(path, "r") as f:
        for line in f:
            line = line.strip()
            if line:
                p, lab = line.rsplit(" ", 1)
                rows.append((p, int(lab)))
    return pd.DataFrame(rows, columns=["path", "label"])


def find_images_dir(rvl_root):
    for cand in [os.path.join(rvl_root, "images"), rvl_root]:
        if os.path.isdir(os.path.join(cand, "imagesa")) or glob.glob(os.path.join(cand, "images?")):
            return cand
    sys.exit(f"Cannot find the RVL-CDIP image folders (imagesa, imagesb, ...) under {rvl_root}")


def find_label_dir(rvl_root):
    for cand in [os.path.join(rvl_root, "labels"), rvl_root]:
        if os.path.isfile(os.path.join(cand, "test.txt")):
            return cand
    sys.exit(f"Cannot find labels/test.txt under {rvl_root}")


def to_jpeg_bytes(tif_path):
    """Reproduces the conversion used for the 100k JPEGs (data_samples/):
    TIFF -> RGB -> JPEG (PIL default quality 75) at full size, then re-open,
    resize to 224x224 with bicubic interpolation and save again as JPEG (quality 75).
    Verified to give pixel-identical images to the existing 100k JPEGs."""
    buf = io.BytesIO()
    Image.open(tif_path).convert("RGB").save(buf, format="JPEG")
    im = Image.open(io.BytesIO(buf.getvalue())).resize((224, 224), Image.BICUBIC)
    out = io.BytesIO()
    im.save(out, format="JPEG")
    return out.getvalue()


def calibrate(subset, img_dir, n=30):
    """Check the conversion against existing 100k JPEG/TIF pairs (decoded pixels)."""
    have = subset[[os.path.isfile(os.path.join(img_dir, q)) and os.path.isfile(j)
                   for q, j in zip(subset["path"], subset["newpath_jpg"])]]
    sample = have.sample(n=min(n, len(have)), random_state=0) if len(have) else have
    diffs = []
    for _, r in sample.iterrows():
        b = to_jpeg_bytes(os.path.join(img_dir, r["path"]))
        x = np.asarray(Image.open(io.BytesIO(b)).convert("L"), dtype=np.float32)
        y = np.asarray(Image.open(r["newpath_jpg"]).convert("L"), dtype=np.float32)
        diffs.append(np.abs(x - y).mean() if x.shape == y.shape else 999.0)
    if not diffs:
        sys.exit("Calibration failed: no 100k JPEG/TIF pairs found.")
    identical = int(sum(d == 0 for d in diffs))
    print(f"conversion check on {len(diffs)} existing 100k images: pixel-identical {identical}/{len(diffs)}, "
          f"mean |diff| {float(np.mean(diffs)):.4f}")
    return identical, len(diffs), float(np.mean(diffs))


def cmd_build(a):
    img_dir = find_images_dir(a.rvl_root)
    lab_dir = find_label_dir(a.rvl_root)
    subset = pd.read_csv(a.subset_csv)
    test = read_label_file(os.path.join(lab_dir, "test.txt"))
    train_list = read_label_file(os.path.join(lab_dir, "train.txt"))
    print(f"official test: {len(test):,} images; 100k subset: {len(subset):,}")

    # provenance check: the 100k subset should come from the official training list
    in_train = subset["path"].isin(set(train_list["path"])).mean()
    idx_ok = (train_list.loc[subset["index"], "path"].to_numpy() == subset["path"].to_numpy()).mean()
    print(f"100k paths found in official train list: {in_train:.4%}; index->train.txt match: {idx_ok:.4%}")

    sub_paths = set(subset["path"])
    sub_names = set(subset["path"].map(os.path.basename))
    test["file"] = test["path"].map(os.path.basename)
    overlap_path = test["path"].isin(sub_paths).sum()
    overlap_name = test["file"].isin(sub_names).sum()
    print(f"official test overlapping the 100k subset: paths={overlap_path}, file names={overlap_name}")
    test = test[~test["path"].isin(sub_paths) & ~test["file"].isin(sub_names)].reset_index(drop=True)

    exact, n, mae = calibrate(subset, img_dir)

    os.makedirs(HELD_DIR, exist_ok=True)
    out_rows, bad = [], []
    t0 = time.time()
    for i, r in test.iterrows():
        dst = os.path.join("data_heldout224", CLASSES[r["label"]], r["file"].rsplit(".", 1)[0] + ".jpg")
        if not os.path.isfile(dst):
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            try:
                b = to_jpeg_bytes(os.path.join(img_dir, r["path"]))
            except Exception as e:  # e.g. a corrupt TIFF
                bad.append((r["path"], repr(e)))
                continue
            with open(dst, "wb") as f:
                f.write(b)
        out_rows.append((r["path"], int(r["label"]), r["file"], dst.replace("\\", "/")))
        if (i + 1) % 5000 == 0:
            print(f"  converted {i+1:,}/{len(test):,} ({time.time()-t0:.0f}s)")
    out = pd.DataFrame(out_rows, columns=["path", "label", "file", "newpath_jpg"])
    out.to_csv(os.path.join(HELD_DIR, "heldout_test.csv"), index=False)
    if bad:
        pd.DataFrame(bad, columns=["path", "error"]).to_csv(os.path.join(HELD_DIR, "skipped.csv"), index=False)
    with open(os.path.join(HELD_DIR, "build_log.json"), "w") as f:
        json.dump({"n_official_test": int(len(test) + overlap_path), "n_heldout": len(out),
                   "overlap_path": int(overlap_path), "overlap_name": int(overlap_name),
                   "subset_in_official_train": float(in_train), "index_match": float(idx_ok),
                   "jpeg_check": {"pixel_identical": exact, "n_checked": n, "mean_abs_diff": mae},
                   "skipped": len(bad),
                   "class_counts": out["label"].value_counts().sort_index().tolist()}, f, indent=1)
    print(f"saved {len(out):,} images to {HELD_DIR}/heldout_test.csv (skipped {len(bad)})")



# ------------------------------------------------------------------ fetch
HF_BASE = "https://huggingface.co/datasets/aharley/rvl_cdip/resolve/main/data/"


def cmd_fetch(a):
    """Stream the official RVL-CDIP archive from Hugging Face and keep only
    (i) the 40,000 official test TIFFs and (ii) a few TIFFs of the 100k subset
    used to calibrate the TIF->JPEG conversion. Nothing else is written to disk."""
    import requests
    import tarfile
    root = a.out_root
    os.makedirs(os.path.join(root, "labels"), exist_ok=True)
    headers = {}
    if os.environ.get("HF_TOKEN"):
        headers["Authorization"] = "Bearer " + os.environ["HF_TOKEN"]
    for name in ["train.txt", "val.txt", "test.txt"]:
        dst = os.path.join(root, "labels", name)
        if not os.path.isfile(dst):
            r = requests.get(HF_BASE + name, headers=headers, timeout=120)
            r.raise_for_status()
            open(dst, "wb").write(r.content)
    test = set(read_label_file(os.path.join(root, "labels", "test.txt"))["path"])
    subset = pd.read_csv(a.subset_csv)
    calib = set(subset.sample(n=300, random_state=0)["path"])
    want = test | calib
    print(f"streaming archive; keeping {len(test):,} test + {len(calib)} calibration TIFFs")
    r = requests.get(HF_BASE + "rvl-cdip.tar.gz", headers=headers, stream=True, timeout=300)
    r.raise_for_status()
    r.raw.decode_content = True
    kept, seen, t0 = 0, 0, time.time()
    with tarfile.open(fileobj=r.raw, mode="r|gz") as tar:
        for m in tar:
            if not m.isfile():
                continue
            seen += 1
            rel = m.name.split("images/", 1)[-1] if "images/" in m.name else m.name
            if rel in want:
                dst = os.path.join(root, "images", rel)
                if not os.path.isfile(dst):
                    os.makedirs(os.path.dirname(dst), exist_ok=True)
                    with open(dst, "wb") as f:
                        f.write(tar.extractfile(m).read())
                kept += 1
            if seen % 20000 == 0:
                print(f"  scanned {seen:,} files, kept {kept:,} ({time.time()-t0:.0f}s)")
            if kept >= len(want):
                break
    print(f"done: kept {kept:,} of {len(want):,} wanted files in {root}/images")

# ------------------------------------------------------------------ cache
def cmd_cache(a):
    from torchvision import transforms
    df = pd.read_csv(a.csv)
    out = a.out or os.path.join(HELD_DIR, "cache_heldout.npy")
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    # identical to curriculum/datasets/rvlcdip.py common_transform up to ToTensor/Normalize
    pre = transforms.Compose([transforms.Resize((224, 224)), transforms.Grayscale(num_output_channels=1)])
    arr = np.lib.format.open_memmap(out, mode="w+", dtype=np.uint8, shape=(len(df), 224, 224))
    t0 = time.time()
    for i, p in enumerate(df["newpath_jpg"]):
        arr[i] = np.asarray(pre(Image.open(p).convert("RGB")), dtype=np.uint8)
        if (i + 1) % 5000 == 0:
            print(f"  cached {i+1:,}/{len(df):,} ({time.time()-t0:.0f}s)")
    arr.flush()
    np.save(out.replace(".npy", "_labels.npy"), df["label"].to_numpy(dtype=np.int64))
    print(f"saved {out}")


# ------------------------------------------------------------------ eval
def load_net(ckpt, device):
    import torch
    sys.path.insert(0, os.getcwd())
    from curriculum.backbones.convnet_4 import ConvNet4
    net = ConvNet4(num_classes=16)
    sd = torch.load(ckpt, map_location="cpu")
    if not isinstance(sd, dict):
        sd = sd.state_dict()
    for k in ["state_dict", "model_state_dict", "net"]:
        if k in sd and isinstance(sd[k], dict):
            sd = sd[k]
    sd = {k.replace("module.", "", 1): v for k, v in sd.items()}
    net.load_state_dict(sd)
    return net.to(device).eval()


def predict(net, cache, device, bs=500):
    import torch
    mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)
    preds = []
    with torch.no_grad():
        for s in range(0, len(cache), bs):
            x = torch.from_numpy(np.ascontiguousarray(cache[s:s + bs])).to(device)
            x = x.float().div_(255.0).unsqueeze(1).expand(-1, 3, -1, -1)
            x = (x - mean) / std
            preds.append(net(x).argmax(1).cpu().numpy())
    return np.concatenate(preds)


def metrics(y, p):
    from sklearn.metrics import f1_score
    return (100.0 * (y == p).mean(), 100.0 * f1_score(y, p, average="macro"),
            100.0 * f1_score(y, p, average="weighted"))


def reported_final_acc(run_dir):
    for name in ["comparison_summary.json", "test_report_final.json"]:
        f = os.path.join(run_dir, "logs", name)
        if os.path.isfile(f):
            try:
                d = json.load(open(f))
                if name == "comparison_summary.json":
                    for k in ["primary", "secondary"]:
                        if "final" in str(d.get(k, {}).get("model_path", "")).lower() or \
                           d.get(k, {}).get("which") == "final":
                            return d[k].get("top1_acc")
                    return d.get("primary", {}).get("top1_acc")
                return d.get("top1_acc") or d.get("accuracy")
            except Exception:
                pass
    return None


def cmd_eval(a):
    import torch
    device = "cuda" if torch.cuda.is_available() else "cpu"
    held = np.load(os.path.join(HELD_DIR, "cache_heldout.npy"), mmap_mode="r")
    yh = np.load(os.path.join(HELD_DIR, "cache_heldout_labels.npy"))
    t20 = os.path.join(HELD_DIR, "cache_test20k.npy")
    have20 = os.path.isfile(t20)
    if have20:
        c20 = np.load(t20, mmap_mode="r")
        y20 = np.load(t20.replace(".npy", "_labels.npy"))
    held = np.asarray(held)  # ~2 GB in RAM; remove this line if memory is short
    rows = []
    labels = {}
    if a.run_list:
        rl = pd.read_csv(a.run_list)
        labels = {os.path.normpath(r): c for r, c in zip(rl["run_dir"], rl["condition"])}
        cfgs = [os.path.join(r, "config.json") for r in rl["run_dir"]]
        missing = [c for c in cfgs if not os.path.isfile(c)]
        if missing:
            print("WARNING: run folders not found:", *missing, sep="\n  ")
    else:
        cfgs = sorted(glob.glob(os.path.join(a.runs_root, "**", "config.json"), recursive=True))
    for cfg_path in cfgs:
        if not os.path.isfile(cfg_path):
            continue
        run = os.path.dirname(cfg_path)
        try:
            cfg = json.load(open(cfg_path))
        except Exception:
            continue
        if str(cfg.get("net", "")) != "convnet4" or int(cfg.get("epochs", 0)) != 150:
            continue
        if a.train_csv_filter and os.path.basename(str(cfg.get("train_csv", ""))) != a.train_csv_filter:
            continue
        ck = glob.glob(os.path.join(run, "models", "final_classifier_seed*.pth"))
        if not ck:
            continue
        net = load_net(ck[0], device)
        ph = predict(net, held, device)
        acc, mf1, wf1 = metrics(yh, ph)
        row = {"condition": labels.get(os.path.normpath(run), ""),
               "run_dir": run.replace("\\", "/"), "method": cfg.get("method"),
               "func_type": cfg.get("func_type", "none"),
               "train_csv": os.path.basename(str(cfg.get("train_csv", cfg.get("train-csv", "")))),
               "seed": cfg.get("seed"), "heldout_acc": acc, "heldout_macro_f1": mf1,
               "heldout_weighted_f1": wf1, "reported_test20k_acc": reported_final_acc(run)}
        if have20:
            row["recomputed_test20k_acc"] = metrics(y20, predict(net, c20, device))[0]
        np.save(os.path.join(HELD_DIR, "pred_" + run.replace("\\", "/").replace("/", "__").replace(":", "") + ".npy"),
                ph.astype(np.int8))
        rows.append(row)
        print(f"{row['method']:6s} {row['func_type']:6s} {row['train_csv']:36s} seed {row['seed']}: "
              f"held-out {acc:.3f}  test20k {row.get('recomputed_test20k_acc', float('nan')):.3f} "
              f"(reported {row['reported_test20k_acc']})")
        del net
        if device == "cuda":
            torch.cuda.empty_cache()
    out = os.path.join(HELD_DIR, a.out)
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"saved {out} ({len(rows)} runs)")


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    f = sp.add_parser("fetch")
    f.add_argument("--out-root", default="rvl_cdip_partial")
    f.add_argument("--subset-csv", default="data/rvl_cdip_dataset_100k.csv")
    b = sp.add_parser("build")
    b.add_argument("--rvl-root", required=True, help="RVL-CDIP folder containing images/ and labels/")
    b.add_argument("--subset-csv", default="data/rvl_cdip_dataset_100k.csv")
    c = sp.add_parser("cache")
    c.add_argument("--csv", required=True)
    c.add_argument("--out", default=None)
    e = sp.add_parser("eval")
    e.add_argument("--runs-root", default="runs")
    e.add_argument("--run-list", default=None,
                   help="CSV with condition,seed,run_dir: evaluate only these runs (e.g. analysis/heldout_runs/final_runs.csv)")
    e.add_argument("--train-csv-filter", default=None,
                   help="with --runs-root: evaluate only runs trained on this CSV, e.g. train_original_weight_reverse.csv")
    e.add_argument("--out", default="heldout_results.csv", help="result file name inside data/heldout/")
    a = ap.parse_args()
    {"fetch": cmd_fetch, "build": cmd_build, "cache": cmd_cache, "eval": cmd_eval}[a.cmd](a)


if __name__ == "__main__":
    main()
