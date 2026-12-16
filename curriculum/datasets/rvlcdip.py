# The code is developed based on 
# https://github.com/THUMNLab/CurML
# Zhou, Y., Chen, H., Pan, Z., Yan, C., Lin, F., Wang, X., & Zhu, W. (2022, October). Curml: A curriculum machine learning library. In Proceedings of the 30th ACM International Conference on Multimedia (pp. 7359-7363).

import os
import numpy as np
import pandas as pd
import torch
from torchvision import transforms
from torch.utils.data import Dataset, DataLoader, Subset
from sklearn.model_selection import train_test_split
from curriculum.datasets.custom_dataset import CustomDataset
from curriculum.datasets.document_dataset import DocumentDataset
from curriculum.datasets.utils import LabelNoise

# common transformation
common_transform = transforms.Compose([
    transforms.Resize((224, 224)),  
    transforms.Grayscale(num_output_channels=3),  
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

def get_rvlcdip_dataset(data_path=None, noise_ratio=0.0, use_huggingface=True, batch_size=16, valid_ratio=0.2, test_ratio=0.2, shuffle=True, 
                        train_frac=1.0, sample_seed=None, subset_indices_path=None,
                        # pre-split CSVs (used first when all three are given)
                        train_csv_path=None, val_csv_path=None, test_csv_path=None):
    """RVL-CDIP dataset load"""
    
    print(f"use_huggingface: {use_huggingface}")

    # data path setting
    if data_path is None:
        data_path = 'data/data_with_combined_difficulty.csv'

    if use_huggingface:
        print("Using Hugging Face RVL-CDIP dataset")
        train_dataset = DocumentDataset(split="train", transform=common_transform)
        valid_dataset = DocumentDataset(split="validation", transform=common_transform)
        test_dataset = DocumentDataset(split="test", transform=common_transform)
    else:
        # 1) all three pre-split CSVs given -> use them as they are
        if train_csv_path and val_csv_path and test_csv_path:
            print("Using pre-split CSVs!")
            from curriculum.datasets.custom_dataset import CustomDataset
            train_full = CustomDataset(csv_path=train_csv_path, transform=common_transform)
            valid_full = CustomDataset(csv_path=val_csv_path,  transform=common_transform)
            test_full  = CustomDataset(csv_path=test_csv_path,  transform=common_transform)

            # keep only the noise option
            train_dataset = LabelNoise(train_full, noise_ratio, 16) if noise_ratio>0 else train_full
            valid_dataset = valid_full
            test_dataset  = test_full

            print(f"Pre-split -> Train: {len(train_dataset)}, Valid: {len(valid_dataset)}, Test: {len(test_dataset)}")
            return train_dataset, valid_dataset, test_dataset

        # 2) otherwise split the full CSV and subsample the training part by train_frac
        print("Using CSV-based dataset!")
        train_dataset, valid_dataset = get_train_valid_dataset(
            csv_path=data_path, test_ratio=test_ratio, valid_ratio=valid_ratio,
            noise_ratio=noise_ratio, transform=common_transform,
            train_frac=train_frac, sample_seed=sample_seed,
            subset_indices_path=subset_indices_path
        )
        test_dataset = get_test_dataset(csv_path=data_path, test_ratio=test_ratio, transform=common_transform)

        
    print(f"Final split -> Train: {len(train_dataset)}, Valid: {len(valid_dataset)}, Test: {len(test_dataset)}")
    return train_dataset, valid_dataset, test_dataset

def get_train_valid_dataset(csv_path, test_ratio, valid_ratio, noise_ratio, transform, train_frac=1.0, sample_seed=None, subset_indices_path=None):
    """Load the RVL-CDIP Training and Validation set based on CSV file"""
    
    full_dataset = CustomDataset(csv_path=csv_path, transform=transform)

    # ---------- split ----------
    # train / test split
    train_indices, test_indices = train_test_split(
        range(len(full_dataset)), test_size=test_ratio, random_state=42
    )
    # train / valid split
    train_indices, valid_indices = train_test_split(
        train_indices, test_size=valid_ratio, random_state=42
    )

    # ---------- subsample the training split by train_frac ----------
    if subset_indices_path is not None and os.path.exists(subset_indices_path):
        # reuse saved absolute indices (NPY or CSV)
        ext = os.path.splitext(subset_indices_path)[1].lower()
        if ext == ".npy":
            saved = np.load(subset_indices_path)
        else:
            # the CSV must have an "index" column
            saved = pd.read_csv(subset_indices_path)["index"].to_numpy()
        keep = sorted(list(set(train_indices).intersection(set(saved.tolist()))))
        train_indices_frac = keep
        print(f"[INFO] Reusing train subset indices: {len(train_indices_frac)}")
    elif 0.0 < train_frac < 1.0:
        rng = np.random.RandomState(sample_seed if sample_seed is not None else 42)
        n_keep = int(len(train_indices) * train_frac)
        sel = rng.choice(len(train_indices), size=n_keep, replace=False)
        train_indices_frac = [train_indices[i] for i in sorted(sel)]
        print(f"[INFO] Train subset: {len(train_indices_frac)} / {len(train_indices)} (frac={train_frac:.2f})")
    else:
        train_indices_frac = train_indices

    # ---------- save index and data CSVs ----------
    # output folder: 'splits_auto/' next to csv_path
    # (kept apart from data/splits/, whose files also hold score, pre_loss and difficulty)
    base_dir = os.path.dirname(csv_path)
    splits_dir = os.path.join(base_dir, "splits_auto")
    os.makedirs(splits_dir, exist_ok=True)

    # (1) index CSVs
    pd.DataFrame({"index": train_indices}).to_csv(os.path.join(splits_dir, "train_indices.csv"), index=False)
    pd.DataFrame({"index": valid_indices}).to_csv(os.path.join(splits_dir, "val_indices.csv"), index=False)
    pd.DataFrame({"index": test_indices}).to_csv(os.path.join(splits_dir, "test_indices.csv"), index=False)
    seed_tag = sample_seed if sample_seed is not None else 42
    frac_name = f"train_indices_frac{train_frac:.2f}_seed{seed_tag}.csv"
    pd.DataFrame({"index": train_indices_frac}).to_csv(os.path.join(splits_dir, frac_name), index=False)

    # (2) data-row CSVs (with newpath_jpg and label)
    df_all = pd.read_csv(csv_path)
    # uncomment the next two lines to keep only the required columns
    # cols_keep = [c for c in df_all.columns if c in ("newpath_jpg", "label")]
    # df_all = df_all[cols_keep]

    df_all.iloc[train_indices].reset_index(drop=True).to_csv(os.path.join(splits_dir, "train.csv"), index=False)
    df_all.iloc[valid_indices].reset_index(drop=True).to_csv(os.path.join(splits_dir, "val.csv"), index=False)
    df_all.iloc[test_indices].reset_index(drop=True).to_csv(os.path.join(splits_dir, "test.csv"), index=False)
    frac_csv_name = f"train_subset_frac{train_frac:.2f}_seed{seed_tag}.csv"
    df_all.iloc[train_indices_frac].reset_index(drop=True).to_csv(os.path.join(splits_dir, frac_csv_name), index=False)

    print(f"[SAVE] Indices → {splits_dir}/(train_indices.csv, val_indices.csv, test_indices.csv, {frac_name})")
    print(f"[SAVE] CSVs    → {splits_dir}/(train.csv, val.csv, test.csv, {frac_csv_name})")

    # ---------- Dataset objects ----------
    train_dataset = torch.utils.data.Subset(full_dataset, train_indices_frac)
    valid_dataset = torch.utils.data.Subset(full_dataset, valid_indices)

    print(f"Split complete -> Train: {len(train_dataset)}, Valid: {len(valid_dataset)}")

    if noise_ratio > 0.0:
        train_dataset = LabelNoise(train_dataset, noise_ratio, 16)  # 16-class

    return train_dataset, valid_dataset

def get_test_dataset(csv_path, test_ratio, transform):
    """Load the RVL-CDIP Test set based on CSV file"""
    
    full_dataset = CustomDataset(csv_path=csv_path, transform=transform)
    
    # train / test split
    _, test_indices = train_test_split(range(len(full_dataset)), test_size=test_ratio, random_state=42)
    
    test_dataset = torch.utils.data.Subset(full_dataset, test_indices)

    return test_dataset

