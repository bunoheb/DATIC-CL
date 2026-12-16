# curriculum/datasets/custom_dataset.py
import os
import pandas as pd
from torchvision import transforms
from torch.utils.data import Dataset
from PIL import Image

class CustomDataset(Dataset):
    def __init__(
        self,
        csv_path=None,
        transform=None,
        df=None,
        root_dir="",
        path_column="newpath_jpg",            # default: newpath_jpg
        label_column="label",
        difficulty_column=None,               # detected automatically if None
    ):
        if df is not None:
            self.df = df.copy()
        elif csv_path is not None:
            self.df = pd.read_csv(csv_path)
        else:
            raise ValueError("Either csv_path or df must be given.")

        self.root_dir = root_dir

        # ---- column checks ----
        if path_column not in self.df.columns:
            raise KeyError(f"Column '{path_column}' not found in CSV. Available: {list(self.df.columns)}")
        if label_column not in self.df.columns:
            raise KeyError(f"Column '{label_column}' not found in CSV.")

        # find the difficulty column
        if difficulty_column is None:
            for cand in ["difficulty", "combined_difficulty", "curriculum_score", "diff"]:
                if cand in self.df.columns:
                    difficulty_column = cand
                    break
        self.difficulty_column = difficulty_column  # None if absent

        # cache values
        self.paths = self.df[path_column].astype(str).tolist()
        self.labels = self.df[label_column].astype(int).tolist()
        if self.difficulty_column is not None:
            self.difficulties = pd.to_numeric(self.df[self.difficulty_column], errors="coerce").fillna(0.5).astype(float).tolist()
        else:
            self.difficulties = [0.5] * len(self.df)

        # default transform
        self.transform = transform or transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406],
                                 [0.229, 0.224, 0.225]),
        ])

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        rel = str(self.paths[idx]).replace("\\", "/").lstrip("/\\")
        img_path = os.path.join(self.root_dir, rel) if self.root_dir else rel
        img_path = os.path.normpath(img_path)

        try:
            img = Image.open(img_path).convert("RGB")
        except Exception as e:
            # returned None is removed in collate_fn
            print(f"Error loading image: {img_path}, Error: {e}")
            return None

        if self.transform:
            img = self.transform(img)

        label = int(self.labels[idx])
        score = float(self.difficulties[idx])

        # returns (image, label, difficulty, path)
        return img, label, score, rel
