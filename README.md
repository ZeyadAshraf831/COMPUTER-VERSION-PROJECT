# COMPUTER VERSION PROJECT

Arabic Handwritten Digit Recognition — computer vision project.

## Dataset

Raw data lives in `data/raw/` and is tracked with **Git LFS** (large files).

| File | Shape |
| --- | --- |
| `csvTrainImages 60k x 784.csv` | 60,000 × 784 |
| `csvTrainLabel 60k x 1.csv` | 60,000 × 1 |
| `csvTestImages 10k x 784.csv` | 10,000 × 784 |
| `csvTestLabel 10k x 1.csv` | 10,000 × 1 |
| `Train + Test Matlab.mat` | MATLAB version of the dataset |

Images are 28×28 grayscale digits flattened to 784 pixels.

## Project structure

```
.
├── data/
│   ├── raw/            # original dataset
│   └── processed/      # train / val / test splits (generated)
├── src/
│   ├── preprocessing.py
│   ├── segmentation.py
│   ├── pipeline.py
│   ├── models/
│   │   ├── custom_cnn.py
│   │   └── resnet_wrapper.py
│   ├── train.py
│   └── evaluate.py
├── app/                # Streamlit / Gradio app
├── saved_models/       # trained model checkpoints
├── reports/            # comparison report + figures
├── README.md
└── requirements.txt
```

## Status

- [x] Project structure
- [x] Raw dataset
- [ ] Preprocessing & segmentation
- [ ] Models & training
- [ ] Evaluation & reports
- [ ] Streamlit / Gradio app

## Setup

```bash
git lfs install
git clone https://github.com/ZeyadAshraf831/COMPUTER-VERSION-PROJECT.git
cd "COMPUTER VERSION PROJECT"

python -m venv .venv
# Windows: .venv\Scripts\activate
pip install -r requirements.txt
```
