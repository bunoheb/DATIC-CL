# DATIC-CL: Difficulty-Aware Textual Image Classification with Curriculum Learning

Code and data for the PeerJ Computer Science article
"DATIC-CL: Difficulty-Aware Textual Image Classification with Curriculum Learning".

DATIC-CL ranks document images by difficulty before training and feeds them to a fixed
classifier from easy to hard. The ranking combines two parts:

- five textual image features (edge pixel count, HOG mean, GLCM contrast,
  GLCM homogeneity, image cosine similarity) with a fixed weight vector;
- an auxiliary loss from an ImageNet-pretrained ResNet-18.

The two parts are merged through percentile ranks. A pre-defined scheduling function
(Linear, Step or Root) then sets the fraction of the ranked training set used at each epoch.

---

## Repository structure

```
DATIC-CL/
├── preprocessing.py            # Difficulty ranking from raw images (Methods, Stages 1-4)
├── train_PreCL.py              # DATIC-CL and all controlled conditions (Linear / Step / Root)
├── train_WithoutCL.py          # No-CL (conventional training)
├── train_AutoCL.py             # SPL and ACL
├── test_WithoutCL.py           # Test-set evaluation of a saved checkpoint (accuracy, F1, per-class, confusion matrix)
├── evaluate_compare.py         # Top-1 accuracy summary across runs
├── scripts/
│   ├── split_dataset.py                        # 100k subset -> train / val / test
│   ├── make_train_original_weight.py           # DATIC-CL ranking (fixed weights, alpha_mix = 0.5)
│   ├── make_train_equal_weight.py              # Equal weights control
│   ├── make_train_loss_only.py                 # Loss-only control
│   ├── make_train_reverse_original_weight.py   # Reverse order control
│   ├── make_train_random.py                    # Random order controls (ordering seeds 2026, 1001, 2002)
│   ├── make_train_leave_one_feature_out.py     # Feature-removal ablation (EC, HM, GC, GH, ICS)
│   ├── make_train_alpha_025.py                 # Rank-mixing sensitivity, alpha_mix = 0.25
│   └── make_train_alpha_075.py                 # Rank-mixing sensitivity, alpha_mix = 0.75
├── analysis/
│   ├── near_duplicate_audit.py     # Path / base-name check and 64-bit pHash audit across splits
│   ├── ics_reference_check.py      # ICS class means: 100k sample vs. training split only
│   ├── time_difficulty_stage.py    # Timing of the one-time difficulty computation (Supplementary S8c)
│   ├── heldout_eval.py             # Evaluation on official RVL-CDIP test images outside the 100k subset (Supplementary S13)
│   └── heldout_runs/               # Run lists used for the held-out evaluation
├── curriculum/                 # Shared library: datasets, backbones, trainers, curriculum algorithms
│   └── backbones/convnet_4.py  # Four-layer CNN classifier used in the paper (--net convnet4)
├── data/
│   ├── rvl_cdip_dataset_100k.csv           # The 100,000 sampled images (index, path, label, file, newpath_jpg)
│   ├── combined_features_with_cosine.csv   # Five textual image features for the 100,000 images
│   └── splits/                             # Train / val / test splits and the difficulty CSVs used in the paper
├── data_samples/               # 224x224 JPEG copies (newpath_jpg); 10 examples per class are included
├── figures/
└── requirements.txt
```

---

## Environment

The experiments in the paper used two machines.

| Experiments | Hardware | Software |
|---|---|---|
| No-CL, DATIC-CL, controlled comparisons, feature removal, rank mixing | Windows 11, RTX 4070 SUPER (12 GB), Ryzen 7 9700X, 32 GB RAM | Python 3.7.2, PyTorch 1.13.1, CUDA 11.7 |
| SPL, DCL, ACL | Windows 11, RTX 3090, Ryzen 7 7800X3D, 32 GB RAM | Python 3.9.18, PyTorch 2.5.1+cu121, CUDA 12.1 |

```bash
conda create -n datic-cl python=3.9 -y
conda activate datic-cl
pip install -r requirements.txt
# install torch / torchvision for your CUDA version, e.g.
pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
```

Other platforms work as long as the dependencies are installed. `preprocessing.py` also needs
TensorFlow, which provides the ResNet-50 used for image cosine similarity. A CPU build is sufficient.

---

## Data

1. Download RVL-CDIP from https://adamharley.com/rvl-cdip/.
2. `data/rvl_cdip_dataset_100k.csv` lists the 100,000 images used in the paper (6,250 per class).
   - `path` is the original RVL-CDIP `.tif` path.
   - `newpath_jpg` is the path of the JPEG copy, relative to the repository root
     (e.g. `data_samples/file folder/2073882680.jpg`).
   - Each copy was made by saving the TIFF as an RGB JPEG (Pillow, quality 75), resizing it to
     224x224 with bicubic interpolation and saving it again as JPEG (quality 75).
     Place the copies at these paths.
3. The splits are in `data/splits/`: 64,000 training, 16,000 validation and 20,000 test
   images. They come from two random 80:20 splits of the rows of
   `data/rvl_cdip_dataset_100k.csv` (seed 42). To check them, run:

   ```bash
   python scripts/split_dataset.py --csv data/rvl_cdip_dataset_100k.csv --outdir data/splits_check
   ```

   The output lists the same images in the same order as `data/splits/`.

4. `data/splits/train.csv` holds the training split together with the auxiliary loss
   (`pre_loss`) of every training image. The scripts in `scripts/` read `pre_loss` from this file.

---

## Difficulty ranking

### Option A: use the released CSVs (exact reproduction)

`data/splits/` contains the training CSV of every condition reported in the paper. Each file
has the same 64,000 images, labels and `pre_loss` values. Only the `difficulty` column
changes from file to file. The trainer sorts samples by `difficulty` in ascending order.

| Condition in the paper | Training CSV | Generated by |
|---|---|---|
| DATIC-CL (Linear / Step / Root) | `train_original_weight.csv` | `scripts/make_train_original_weight.py` |
| Equal weights (Root) | `train_equal_weight.csv` | `scripts/make_train_equal_weight.py` |
| Loss-only (Root) | `train_loss_only.csv` | `scripts/make_train_loss_only.py` |
| Reverse order (Root) | `train_original_weight_reverse.csv` | `scripts/make_train_reverse_original_weight.py` |
| Random order 1 / 2 / 3 (Root) | `train_random.csv`, `train_random_1001.csv`, `train_random_2002.csv` | `scripts/make_train_random.py [seed]` |
| DATIC-CL without GH / EC / HM / GC / ICS (Root) | `train_no_gh.csv`, `train_no_ec.csv`, `train_no_hm.csv`, `train_no_gc.csv`, `train_no_ics.csv` | `scripts/make_train_leave_one_feature_out.py` |
| alpha_mix = 0.25 / 0.75 (Root) | `train_alpha_025.csv`, `train_alpha_075.csv` | `scripts/make_train_alpha_025.py`, `scripts/make_train_alpha_075.py` |

Run the scripts from the repository root, for example
`python scripts/make_train_original_weight.py`. The scripts read
`data/combined_features_with_cosine.csv` and `data/splits/train.csv`. Each script follows the
same steps:

1. Standardize the five features with statistics of the 64,000 training images.
2. Apply the weight vector and min-max normalize the weighted sum.
3. Average the percentile ranks of this feature score and `pre_loss` (alpha_mix = 0.5 unless stated).

The fixed weight vector (EC, HM, GC, GH, ICS) is:

```
[5.45181307e-04, 7.04235147e-02, 8.65753411e-03, 7.55394259e-01, 1.64979511e-01]
```

### Option B: compute the ranking from the images

```bash
python preprocessing.py \
    --data-csv data/rvl_cdip_dataset_100k.csv \
    --train-csv data/splits/train.csv \
    --out-dir data/difficulty
```

`preprocessing.py` runs Stages 1-4 of the Methods section:

1. **Textual image features.** Computed on the grayscale 224x224 JPEG copies listed in `newpath_jpg`:
   - Canny edge count (thresholds 100/200);
   - HOG mean (8 orientations, 16x16 cells, 1x1 blocks);
   - GLCM contrast and homogeneity (distance 1, angle 0, 256 levels, symmetric, normalized).
2. **Image cosine similarity.** Uses 2,048-D ResNet-50 embeddings with global average pooling
   (RGB input at 224x224, pixel values scaled to [0, 1]).
   The class means are computed over the 100,000 sampled images. Use `--ics-reference train`
   to compute them from the training split only; this yields a practically identical
   training order (Spearman rho = 1.000).
3. **Auxiliary loss.** Comes from an ImageNet ResNet-18 whose final layer is replaced by an
   untrained 16-class layer. The model runs in evaluation mode with no gradients and
   no fine-tuning.
4. **Final difficulty.** Combines the two parts as described in Option A.

The script writes `train_difficulty.csv` together with the intermediate features.

**Weight search.** The weights were selected once by a random search:
- 10,000 candidates are drawn from Dirichlet([1,1,1,1,1]).
- Each candidate is scored by the MSE between the weighted sum of the unstandardized features
  and a uniform random target.
- No labels, predictions or accuracies are used.

`--search-weights` repeats this procedure. The original search was not seeded, so the released
CSVs use the fixed vector above.

**Auxiliary loss values.** The newly initialized 16-class layer makes the auxiliary loss depend
on the initialization seed. To reproduce the reported numbers exactly, use the released
`pre_loss` values (Option A).

---

## Training

All reported runs use classifier seeds 22, 42, 72, 123 and 1234 and the four-layer CNN
(`--net convnet4`). Training settings are:

- batch size 64, learning rate 1e-4;
- SGD (momentum 0.9, weight decay 5e-4) with cosine annealing;
- 150 epochs; results are reported at the epoch-150 Final checkpoint.

Each run is saved to `runs/<method>/<data>/<schedule>/seed<seed>/<timestamp>/` with
`config.json`, logs and the best and final checkpoints.

**No-CL**
```bash
for s in 22 42 72 123 1234; do
  python train_WithoutCL.py --method Base --data rvl --net convnet4 --seed $s --epochs 150 \
    --batch-size 64 --lr 1e-4 --train_frac 1.0 \
    --train_csv data/splits/train_original_weight.csv \
    --val_csv data/splits/val.csv --test_csv data/splits/test.csv
done
```
No-CL ignores the `difficulty` column. Any of the training CSVs gives the same images.

**DATIC-CL (Root / Linear / Step)**
```bash
for f in root linear step; do
  for s in 22 42 72 123 1234; do
    python train_PreCL.py --method PreCL --data rvl --net convnet4 --seed $s --epochs 150 \
      --batch-size 64 --lr 1e-4 --func-type $f --num-steps 50 --epochs-per-step 3 \
      --train-csv data/splits/train_original_weight.csv \
      --val-csv data/splits/val.csv --test-csv data/splits/test.csv
  done
done
```

**Controlled comparisons, feature removal and rank mixing (Root pacing)**

Use the same `train_PreCL.py` command with `--func-type root` and replace `--train-csv` with
the CSV listed in the table above. Two conditions use fewer seeds:
- Random orders 2 and 3 use classifier seeds 42, 72 and 1234.
- The removals of EC, HM, GC and ICS use seed 42 only.

**SPL and ACL**
```bash
python train_AutoCL.py --variant SPL --data rvl --net convnet4 --seed 42 --epochs 150 \
  --batch-size 64 --lr 1e-4 --start-rate 0.5 --grow-epochs 149 --grow-fn linear --weight-fn hard
```
ACL also needs a teacher checkpoint (`--teacher`). The ACL analyses follow a separate
100-epoch protocol, described in the paper. `train_AutoCL.py` reads
`data/rvl_cdip_dataset_100k.csv` and splits it with seed 42, which gives the same
training, validation and test images as `data/splits/`.

**DCL**

DCL (Wang et al., 2019) was run as a comparison method with a separate implementation that is not included in this repository. Its seed-level results are given in Supplementary S1b.

---

## Evaluation

```bash
python test_WithoutCL.py --data rvl --net convnet4 --seed 42 --gpu 0 \
  --model-path runs/PreCL/rvl/root/seed42/<timestamp>/models/final_classifier_seed42.pth \
  --compare-siblings --save-report \
  --train_csv data/splits/train_original_weight.csv \
  --val_csv data/splits/val.csv --test_csv data/splits/test.csv
```

All reported results use the epoch-150 Final checkpoint (`final_classifier_seed<seed>.pth`).
`test_WithoutCL.py` loads any saved classifier, including PreCL runs, and evaluates it on the
20,000-image test split. It writes the following files to the run's `logs/` folder:
- `classification_report_final.json`: per-class precision, recall and F1, plus macro and
  weighted averages;
- `confusion_matrix_final.csv`;
- `test_report_final.json`.

With `--compare-siblings`, it also evaluates the best checkpoint and writes
`comparison_summary.json`.

To summarize top-1 accuracy over many runs, use:

```bash
python evaluate_compare.py --root runs --method-filter Base,PreCL --data-filter rvl --which final
```

---

## Additional analyses

```bash
# split overlap audit (file paths, base names, 64-bit pHash)
python analysis/near_duplicate_audit.py --train data/splits/train.csv --val data/splits/val.csv --test data/splits/test.csv

# ICS class means from the 100k sample vs. the training split only
python analysis/ics_reference_check.py --features data/combined_features_with_cosine.csv

# one-time difficulty computation cost on a 2,000-image sample
python analysis/time_difficulty_stage.py --csv data/splits/train.csv --path-col newpath_jpg
```

### Held-out evaluation (Supplementary S13)

The held-out set contains the 29,969 official RVL-CDIP test images that are not in the
100,000-image subset. None of them was used for training, validation, testing, feature
extraction or the ACL analyses. The saved Final checkpoints are evaluated without retraining.

```bash
# 1) list the official test images outside the subset and convert them to JPEG
python analysis/heldout_eval.py build --rvl-root <path-to-rvl-cdip> --subset-csv data/rvl_cdip_dataset_100k.csv
#    (without a local RVL-CDIP copy, run `python analysis/heldout_eval.py fetch` first
#     and then use --rvl-root rvl_cdip_partial)

# 2) decode the images once into a cache
python analysis/heldout_eval.py cache --csv data/heldout/heldout_test.csv
python analysis/heldout_eval.py cache --csv data/splits/test.csv --out data/heldout/cache_test20k.npy

# 3) evaluate the Final checkpoints listed in a run list
python analysis/heldout_eval.py eval --run-list analysis/heldout_runs/final_runs.csv
python analysis/heldout_eval.py eval --run-list analysis/heldout_runs/reverse_runs.csv --out heldout_results_reverse.csv
```

Each run list has the columns `condition`, `seed`, `run_dir` and `test20k_acc_logged`.
`run_dir` points to a training run folder (`runs/<method>/rvl/<net>/seed<seed>/<timestamp>`);
edit it to match your own runs. The script also re-evaluates each checkpoint on the
20,000-image test split and compares the result with the accuracy logged during training.
The converted images are written to `data_heldout224/` and the results to `data/heldout/`.

---

## Acknowledgements

This project builds on the CurML library, which provided the curriculum-learning framework
adapted here for textual image classification.

## License

See `LICENSE`.
