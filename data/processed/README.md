# Combined Arabic-Indic Digit Dataset

This folder contains the merged dataset:

- **70,000** images from the CSV dataset in `data/raw/` (the data downloaded from the browser: 60k train + 10k test).
- **138** handwritten images extracted from the scanned PDF `data set.pdf`.

All images are **28×28 grayscale**, stored as `uint8` in the range `0–255`
(white digit on a black background), with labels `0–9`.

> **Orientation fix:** the Kaggle CSV stores each 28×28 image in column-major
> (MATLAB) order. The preparation step originally kept the raw rows, which
> transposed every CSV digit. The CSV-sourced samples have been transposed
> back to upright orientation with `scripts/fix_dataset_orientation.py`.
> The `source == 1` (PDF) samples were already upright and were not changed.
> If the dataset is regenerated from scratch, apply the same fix (or reshape
> the CSV as `arr.reshape(28, 28).T`) before saving.

> Label mapping: `0 = ٠`, `1 = ١`, `2 = ٢`, `3 = ٣`, `4 = ٤`,
> `5 = ٥`, `6 = ٦`, `7 = ٧`, `8 = ٨`, `9 = ٩`.

## Split

A reproducible stratified **70 / 15 / 15** split was created with
`random_state = 42`. The handwritten samples were split per class so that
each class is represented in train, validation, and test whenever possible.

| Split | Total | CSV | Handwritten |
|-------|------:|----:|------------:|
| train | 49,098 | 49,000 | 98 |
| val   | 10,520 | 10,500 | 20 |
| test  | 10,520 | 10,500 | 20 |
| **total** | **70,138** | **70,000** | **138** |

Per-class totals:

| Label | Arabic-Indic | Total | CSV | Handwritten |
|------:|:------------:|------:|----:|------------:|
| 0 | ٠ | 7,000 | 7,000 | 0 |
| 1 | ١ | 7,015 | 7,000 | 15 |
| 2 | ٢ | 7,016 | 7,000 | 16 |
| 3 | ٣ | 7,013 | 7,000 | 13 |
| 4 | ٤ | 7,018 | 7,000 | 18 |
| 5 | ٥ | 7,009 | 7,000 | 9 |
| 6 | ٦ | 7,022 | 7,000 | 22 |
| 7 | ٧ | 7,028 | 7,000 | 28 |
| 8 | ٨ | 7,010 | 7,000 | 10 |
| 9 | ٩ | 7,007 | 7,000 | 7 |

The handwritten PDF did not contain any `٠` samples (the PDF pages are mostly
larger handwritten digits; `٠` is usually a small dot). The CSV data still
provides 7,000 zero samples.

## Files

```
data/processed/
├── train/
│   ├── images.npy     # uint8 [49098, 784]
│   ├── labels.npy     # uint8 [49098]
│   ├── source.npy     # uint8 [49098]  0 = CSV, 1 = handwritten
│   └── manifest.csv   # index,label,source
├── val/
│   └── ...            # same structure, 10,520 images
├── test/
│   └── ...            # same structure, 10,520 images
├── combined_dataset.npz
│   # X_train, y_train, source_train,
│   # X_val, y_val, source_val,
│   # X_test, y_test, source_test
├── class_names.json   # {"0": "٠", ..., "9": "٩"}
├── dataset_info.json  # split sizes and class distributions
└── handwritten/
    ├── images.npy     # uint8 [138, 28, 28]
    ├── labels.npy     # uint8 [138]
    ├── pages.npy      # int16 [138]  (PDF page numbers)
    ├── labels.csv     # page,label
    └── preview.png    # labelled contact sheet for review
```

## Loading the data

```python
import numpy as np

X_train = np.load("data/processed/train/images.npy")
y_train = np.load("data/processed/train/labels.npy")
source_train = np.load("data/processed/train/source.npy")

# For a CNN:
X_train = X_train.reshape(-1, 28, 28, 1).astype("float32") / 255.0

print(X_train.shape, y_train.shape, source_train.shape)
# (49098, 28, 28, 1) (49098,) (49098,)
```

`source == 1` marks the handwritten samples. You can use this flag to
oversample the handwritten data during training if you want the model to pay
more attention to real handwriting:

```python
# Example: repeat handwritten training samples 10 times
hand_idx = np.where(source_train == 1)[0]
X_train = np.concatenate([X_train, X_train[hand_idx].repeat(9, axis=0)])
y_train = np.concatenate([y_train, y_train[hand_idx].repeat(9)])
```

## Handwritten data extraction

The PDF pages `0–138` were rendered at 200 DPI, the blue ink was isolated,
the largest digit contour was cropped, normalized, resized to fit in 20×20,
and centered in a 28×28 canvas. Page 91 was excluded because it contains a
photo/table texture in addition to a very faint digit; pages 139–142 are
phone screenshots and were not used.

The labels in `handwritten/labels.csv` were assigned by visually reviewing
every page. If you find a wrong label, edit that CSV and re-run:

```bash
python scripts/prepare_dataset.py
```

This regenerates the handwritten arrays and the train/val/test splits.

## Reproducing

From the project root:

```bash
python scripts/prepare_dataset.py
```

Requirements: `numpy`, `pandas`, `opencv-python`, `Pillow`, `scikit-learn`,
`PyMuPDF`.

The script uses `random_state=42`; changing `--seed` changes the split.
