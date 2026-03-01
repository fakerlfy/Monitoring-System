import os
import torch
from torch.utils.data import Dataset
import rasterio
import numpy as np

class WHUSegDataset(Dataset):
    def __init__(self, root, split="train"):
        self.img_dir = os.path.join(root, split, "image")
        self.lbl_dir = os.path.join(root, split, "label")
        self.names = sorted(os.listdir(self.img_dir))

    def __len__(self):
        return len(self.names)

    def __getitem__(self, idx):
        name = self.names[idx]

        img_path = os.path.join(self.img_dir, name)
        lbl_path = os.path.join(self.lbl_dir, name)

        with rasterio.open(img_path) as src:
            img = src.read().astype(np.float32) / 255.0  # C,H,W

        with rasterio.open(lbl_path) as src:
            lbl = src.read(1)
            lbl = (lbl > 0).astype(np.int64)  # H,W

        return torch.from_numpy(img), torch.from_numpy(lbl)
