#!/usr/bin/env python3
"""
Near-duplicate audit across train / validation / test splits (perceptual hash).

Each image is reduced to a 64-bit perceptual hash (pHash). Two images whose
hashes differ in only a few bits (small Hamming distance) look almost the same,
even if the files differ (re-scan, re-compression, small shifts).
The script compares every test image with every train and validation image,
and every validation image with every train image.

Install:
    pip install pillow imagehash numpy pandas

Usage (each split given as a CSV/TXT list of image paths, or as a folder):
    python near_duplicate_audit.py \
        --train train.csv --val val.csv --test test.csv \
        --col path --root /path/to/rvl-cdip/images \
        --out audit_out

    --col   column name holding the image path (CSV only; omit for a plain
            text file with one path per line)
    --root  prefix joined to relative paths (omit if paths are absolute)

Outputs (in --out):
    hashes.csv            split, path, phash (hex)   -- reused on re-runs
    flagged_pairs.csv     every cross-split pair with distance <= --max-dist
    summary.txt           counts per split pair and threshold
    pairs_preview/        side-by-side images for the closest pairs (to check by eye)
"""
import argparse
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from PIL import Image

try:
    import imagehash
except ImportError:
    sys.exit("Install imagehash first: pip install imagehash")

IMG_EXT = {".tif", ".tiff", ".png", ".jpg", ".jpeg", ".bmp"}


def read_list(spec, col, root):
    """Return a list of image paths from a CSV/TXT file or a folder."""
    if os.path.isdir(spec):
        paths = []
        for d, _, files in os.walk(spec):
            for f in files:
                if os.path.splitext(f)[1].lower() in IMG_EXT:
                    paths.append(os.path.join(d, f))
        return sorted(paths)
    if col:
        paths = pd.read_csv(spec)[col].astype(str).tolist()
    else:
        with open(spec, encoding="utf-8") as fh:
            paths = [ln.strip() for ln in fh if ln.strip()]
    if root:
        paths = [p if os.path.isabs(p) else os.path.join(root, p) for p in paths]
    return paths


def phash_one(path):
    try:
        with Image.open(path) as im:
            im = im.convert("L")
            h = imagehash.phash(im, hash_size=8)  # 64 bits
        return path, str(h)
    except Exception as e:  # unreadable file
        return path, None


def hash_all(paths, workers):
    out = {}
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for i, (p, h) in enumerate(ex.map(phash_one, paths, chunksize=64), 1):
            out[p] = h
            if i % 5000 == 0:
                print(f"  hashed {i:,}/{len(paths):,}", flush=True)
    return out


def to_uint64(hex_list):
    return np.array([int(h, 16) for h in hex_list], dtype=np.uint64)


# popcount for uint64 arrays (works on any NumPy version)
_POP8 = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


def popcount64(x):
    b = x.view(np.uint8).reshape(*x.shape, 8)
    return _POP8[b].sum(axis=-1, dtype=np.uint8)


def compare(qa, qb, max_dist, chunk=128):
    """Yield (i, j, dist) for all pairs with Hamming distance <= max_dist."""
    for s in range(0, len(qa), chunk):
        block = qa[s:s + chunk, None] ^ qb[None, :]
        d = popcount64(block)
        ii, jj = np.nonzero(d <= max_dist)
        for i, j in zip(ii, jj):
            yield s + i, j, int(d[i, j])


def save_preview(pairs, out_dir, n=40):
    os.makedirs(out_dir, exist_ok=True)
    for k, r in enumerate(pairs.head(n).itertuples(), 1):
        try:
            a = Image.open(r.path_a).convert("L")
            b = Image.open(r.path_b).convert("L")
            h = 600
            a = a.resize((int(a.width * h / a.height), h))
            b = b.resize((int(b.width * h / b.height), h))
            canvas = Image.new("L", (a.width + b.width + 20, h), 255)
            canvas.paste(a, (0, 0))
            canvas.paste(b, (a.width + 20, 0))
            name = f"{k:03d}_d{r.distance}_{r.split_a}-{r.split_b}.png"
            canvas.save(os.path.join(out_dir, name))
        except Exception:
            pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", required=True)
    ap.add_argument("--val", required=True)
    ap.add_argument("--test", required=True)
    ap.add_argument("--col", default=None)
    ap.add_argument("--root", default=None)
    ap.add_argument("--out", default="audit_out")
    ap.add_argument("--max-dist", type=int, default=8,
                    help="largest Hamming distance to record (of 64 bits)")
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    splits = {s: read_list(getattr(args, s), args.col, args.root)
              for s in ("train", "val", "test")}
    for s, p in splits.items():
        print(f"{s}: {len(p):,} images")

    cache = os.path.join(args.out, "hashes.csv")
    if os.path.exists(cache):
        print("Using cached hashes:", cache)
        hdf = pd.read_csv(cache)
    else:
        rows = []
        for s, paths in splits.items():
            print(f"Hashing {s} ...")
            hs = hash_all(paths, args.workers)
            rows += [(s, p, hs[p]) for p in paths]
        hdf = pd.DataFrame(rows, columns=["split", "path", "phash"])
        hdf.to_csv(cache, index=False)

    bad = hdf["phash"].isna().sum()
    if bad:
        print(f"WARNING: {bad} images could not be read (see hashes.csv)")
    hdf = hdf.dropna(subset=["phash"]).reset_index(drop=True)

    by = {s: hdf[hdf.split == s].reset_index(drop=True) for s in splits}
    arr = {s: to_uint64(by[s]["phash"]) for s in splits}

    records = []
    for a, b in (("test", "train"), ("test", "val"), ("val", "train")):
        print(f"Comparing {a} x {b} ...")
        for i, j, d in compare(arr[a], arr[b], args.max_dist):
            records.append((a, by[a].path[i], b, by[b].path[j], d))
    pairs = pd.DataFrame(records, columns=["split_a", "path_a", "split_b", "path_b", "distance"])
    pairs = pairs.sort_values("distance").reset_index(drop=True)
    pairs.to_csv(os.path.join(args.out, "flagged_pairs.csv"), index=False)

    lines = [f"Images hashed: train {len(by['train']):,}, val {len(by['val']):,}, "
             f"test {len(by['test']):,} (unreadable: {bad})", ""]
    for a, b in (("test", "train"), ("test", "val"), ("val", "train")):
        sub = pairs[(pairs.split_a == a) & (pairs.split_b == b)]
        lines.append(f"{a} vs {b}:")
        for t in (0, 2, 4, 6, 8):
            if t > args.max_dist:
                continue
            s = sub[sub.distance <= t]
            lines.append(f"  distance <= {t}: {len(s):,} pairs; "
                         f"{s.path_a.nunique():,} distinct {a} images involved "
                         f"({s.path_a.nunique() / max(len(by[a]), 1):.2%} of {a})")
        lines.append("")
    txt = "\n".join(lines)
    print(txt)
    with open(os.path.join(args.out, "summary.txt"), "w") as fh:
        fh.write(txt)

    save_preview(pairs, os.path.join(args.out, "pairs_preview"))
    print("Done. Check pairs_preview/ by eye before interpreting the counts.")


if __name__ == "__main__":
    main()
