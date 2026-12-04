# Handwritten Arabic-Indic Digits

Handwritten Arabic-Indic digit recognition with a custom CNN, a fine-tuned
ResNet18, and a Gradio web application.

The project reads a handwritten number such as **٢٣٧٩** from a photo or
webcam frame and returns **2379**.

## Highlights

- Ten classes: **٠ ١ ٢ ٣ ٤ ٥ ٦ ٧ ٨ ٩** (0–9).
- **70,138** training images: 70,000 CSV samples plus 138 handwritten PDF
  samples.
- Custom CNN at **99.33%** and ResNet18 at **99.63%** on the main test set.
- **Auto** mode averages both models and is the recommended setting.
- Per-digit confidence, annotated boxes, and normalized digit crops.
- Automatic correction of sideways and upside-down photos, with a manual
  **Orientation** override.
- Camera capture, upload, drag-and-drop, and paste from the clipboard.

## Documentation

A complete project report is available as a Word document:

- [`docs/Handwritten_Arabic_Indic_Digits_Documentation.docx`](docs/Handwritten_Arabic_Indic_Digits_Documentation.docx)

It covers the dataset, preprocessing, segmentation, model architectures,
training, evaluation, the application, limitations, and future work.

## Results

| Model | Main test accuracy | Model size | Inference |
| --- | ---: | ---: | ---: |
| Custom CNN | 99.33% | 1.68 MB | 1.3 ms/digit |
| ResNet18 | 99.63% | 44.8 MB | 7.3 ms/digit |
| Auto ensemble | 99.64% | 46.5 MB combined | 1.4 ms/digit (batched) |

The main test set is dominated by CSV samples. On a domain-shift check over
the 138 handwritten PDF samples, the ensemble reaches **89.13%**, compared
with 81.16% for the CNN and 86.96% for ResNet18. The Word report includes the
full discussion of the domain shift between clean dataset digits and real
phone photos.

## Dataset

The dataset combines two sources: a public CSV dataset and handwritten digits
that we wrote and collected ourselves.

### 1. Public dataset (CSV)

Raw data lives in `data/raw/` and is tracked with **Git LFS** (large files).

| File | Shape |
| --- | --- |
| `csvTrainImages 60k x 784.csv` | 60,000 × 784 |
| `csvTrainLabel 60k x 1.csv` | 60,000 × 1 |
| `csvTestImages 10k x 784.csv` | 10,000 × 784 |
| `csvTestLabel 10k x 1.csv` | 10,000 × 1 |

Images are 28×28 grayscale digits flattened to 784 pixels (70,000 images in
total).

> The Kaggle CSV stores each 28×28 image in column-major (MATLAB) order. The
> CSV-sourced samples were transposed back to upright orientation before
> training. See `reports/orientation_fix.md` for the full investigation.

### 2. Our own handwritten digits

To add real handwriting styles, we wrote Arabic-Indic digits by hand and built
this part of the dataset ourselves (**138 digits**):

1. The digits were written on paper and digitized as PDF pages.
2. Each digit was cropped from its page and labeled with its class (0–9).
3. Every crop was converted to the same format as the CSV images: 28×28
   grayscale, white digit on a black background, values in [0, 1].

These samples are stored in `data/processed/handwritten/`:
`images.npy`, `labels.npy`, `pages.npy` (source page of each digit),
`labels.csv`, `preview.png`, `crops/` (28×28 images) and `by_class/`.

### Combining and splitting

The CSV images and our handwritten digits were merged into one dataset of
**70,138 images**, then split 70 / 15 / 15 into **49,098 training**,
**10,520 validation**, and **10,520 test** images (`data/processed/`). The
handwritten digits were split the same way, so each of the three sets contains
some of them.

Every image keeps a `source` tag (`source.npy`): `0` = CSV dataset,
`1` = our handwritten digits. This lets `evaluate.py` report accuracy
separately on each source. The test set is never used during training or model
selection.
## Project structure

```
.
├── app/
│   └── app.py                 # Gradio application
├── data/
│   ├── raw/                   # original dataset (Git LFS)
│   └── processed/             # train / val / test splits
├── docs/
│   ├── assets/                # figures used in the report
│   ├── build_documentation.py # regenerates the Word report
│   └── Handwritten_Arabic_Indic_Digits_Documentation.docx
├── reports/                   # metrics, histories, confusion matrices
├── saved_models/              # trained checkpoints
├── src/
│   ├── dataset.py
│   ├── evaluate.py
│   ├── pipeline.py
│   ├── preprocessing.py
│   ├── segmentation.py
│   ├── train.py
│   └── models/
│       ├── custom_cnn.py
│       ├── ensemble.py
│       └── resnet_wrapper.py
├── README.md
└── requirements.txt
```

## Status

- [x] Project structure
- [x] Raw dataset
- [x] Preprocessing & segmentation
- [x] Models & training
- [x] Evaluation & reports
- [x] Gradio app
- [x] Project documentation

## Setup

```bash
git lfs install
git clone https://github.com/ZeyadAshraf831/Handwritten-Arabic-Indic-Digits.git
cd Handwritten-Arabic-Indic-Digits

python -m venv .venv
# Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Run the app

```bash
python app/app.py
```

The app opens on <http://127.0.0.1:7860>. Besides uploading an image, you can
take a photo directly from the webcam/camera (the **Camera** button on the
image panel).

If a photo is sideways or upside down, use the **Orientation** dropdown.
**Auto** handles most rotated photos; the manual options override it.

Browsers only allow camera access on `localhost` or HTTPS. To use the camera
from a phone, expose the app through Gradio's HTTPS tunnel:

```bash
# Windows PowerShell
$env:APP_HOST="0.0.0.0"; $env:APP_SHARE="1"; python app/app.py
```

Useful environment variables:

| Variable | Default | Meaning |
| --- | --- | --- |
| `APP_PORT` | `7860` | Port to listen on |
| `APP_HOST` | `127.0.0.1` | Bind address (`0.0.0.0` for LAN) |
| `APP_SHARE` | `0` | `1` creates a public HTTPS Gradio link |
| `APP_INBROWSER` | `1` | `0` disables auto-opening the browser |

## Regenerating the Word report

```bash
pip install python-docx matplotlib
python docs/build_documentation.py
```

The script rebuilds the figures in `docs/assets/` and writes the Word document
to `docs/Handwritten_Arabic_Indic_Digits_Documentation.docx`.
