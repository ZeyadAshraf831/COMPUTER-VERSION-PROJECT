# Why the model predicted 8854 for ٢٣٧٩

## Symptom

The app segmented the four digits correctly, but the Custom CNN returned
`8854` while the input was `٢٣٧٩`. Every prediction was made with very high
confidence, so this was not a threshold/confidence problem.

## Root cause

The Kaggle CSV stores each 28×28 image in **column-major (MATLAB) order**.
`scripts/prepare_dataset.py` stacked the raw CSV rows without reshaping them,
and `DigitNpyDataset` later did `reshape(28, 28)` (row-major). That transposes
every CSV digit.

The model therefore learned to recognise **sideways** digits. The test set was
stored the same way, so the reported test accuracy (99.4%) was high even though
the model had never seen an upright digit. Real photos (and the PDF samples)
are upright, so inference was out of distribution.

## Evidence

| Check | Result |
| --- | --- |
| Old model on the stored (transposed) test set | 99.4% |
| Old model on the same test set, transposed back to upright | 23.3% |
| Old model on the app crops | `[8, 8, 5, 4]` |
| Old model on the app crops after transposing them | `[2, 3, 7, 9]`, confidence ≈ 1.0 |

The label-1 rows in the raw CSV have horizontal strokes; after transposing
them they become vertical strokes, which is how `١` is written. This confirms
the orientation bug at the source.

## Fix

1. `scripts/fix_dataset_orientation.py` transposes only the CSV-sourced
   samples (`source == 0`). The PDF samples (`source == 1`) were already
   upright and were left untouched.
2. Retrained the Custom CNN and ResNet18 on the corrected dataset.
3. Added light augmentation (small affine transforms and blur) so the model is
   less sensitive to real-photo scale, position, and stroke width.

## Result

The same image now produces:

```
٢٣٧٩  ->  2379
```

The corrected Custom CNN reaches 99.3% on the corrected test set and 81% on
the 138 handwritten PDF samples (direct inference).

## If the dataset is regenerated

Apply the same transpose when reading the CSV:

```python
X = X.reshape(-1, 28, 28).transpose(0, 2, 1).reshape(-1, 784)
```

or run `python scripts/fix_dataset_orientation.py` after preparation.
