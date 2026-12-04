from pathlib import Path
import numpy as np
import torch
from torch.utils.data import Dataset
from torchvision.transforms import v2


class DigitNpyDataset(Dataset):

    def __init__(self, split_dir, augment=False):
        d = Path(split_dir)
        imgs = np.load(d / "images.npy").astype(np.float32)
        if imgs.max() > 1.5:
            imgs /= 255.0
        imgs = imgs.reshape(-1, 28, 28)
        self.x = torch.from_numpy(imgs).unsqueeze(1)
        self.y = torch.from_numpy(np.load(d / "labels.npy").astype(np.int64))

        src = d / "source.npy"
        self.source = np.load(src, allow_pickle=True) if src.exists() else None

        # Keep the model robust to the small scale / position / stroke
        # differences between clean dataset digits and real photos.
        self.augment = (
            v2.Compose([
                v2.RandomAffine(
                    degrees=8,
                    translate=(0.08, 0.08),
                    scale=(0.88, 1.12),
                    shear=4,
                    interpolation=v2.InterpolationMode.BILINEAR,
                    fill=0,
                ),
                v2.RandomApply(
                    [v2.GaussianBlur(kernel_size=3, sigma=(0.1, 0.8))], p=0.25
                ),
            ])
            if augment
            else None
        )

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        x = self.x[i]
        if self.augment is not None:
            x = self.augment(x)
        return x, self.y[i]