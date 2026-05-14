# Fake News Detection — NLP

End-to-end NLP pipeline that classifies news articles as **real** or **fake**. Compares a classical TF-IDF baseline against a fine-tuned **DistilBERT** transformer, with reproducible scripts, evaluation, and an interactive Streamlit demo.

---

## Highlights

- Classical baselines: **TF-IDF + Logistic Regression / Linear SVM / Multinomial Naive Bayes** (CPU, trains in ~30 s each).
- Transformer: **DistilBERT** fine-tune, tuned for a **4 GB GPU** (GTX 1650) with mixed precision and gradient accumulation. Also runs on a free Colab T4.
- Reproducible: single config (`config/config.yaml`), single command (`scripts/run_all.sh`).
- Demo: CLI predict + Streamlit web app.

---

## Dataset

[**Kaggle: emineyetm/fake-news-detection-datasets**](https://www.kaggle.com/datasets/emineyetm/fake-news-detection-datasets)

| Source file | Rows | Label |
|---|---:|---|
| `Fake.csv` | 23,481 | `0` (fake) |
| `True.csv` | 21,417 | `1` (real) |
| **Total** | **44,898** | |

Columns used: `title`, `text`. Articles with fewer than 20 characters after cleaning are dropped (9 rows).

### Splits

Stratified by label, seed `42`. Train 70% / Val 15% / Test 15%.

| Split | Rows | Fake | Real |
|---|---:|---:|---:|
| train | 31,421 | 16,432 | 14,989 |
| val   |  6,734 |  3,521 |  3,213 |
| test  |  6,734 |  3,521 |  3,213 |

---

## Results

All scores on the **held-out test split** (6,734 articles, never seen during training).

| Model | Accuracy | Precision | Recall | F1 | Train time | Hardware |
|---|---:|---:|---:|---:|---:|---|
| Multinomial Naive Bayes (TF-IDF) | 0.9606 | 0.9538 | 0.9642 | 0.9590 | 26 s | CPU |
| Logistic Regression (TF-IDF, 1–2 grams) | 0.9942 | 0.9922 | 0.9956 | 0.9939 | 27 s | CPU |
| Linear SVM (TF-IDF, 1–2 grams) | 0.9961 | 0.9950 | 0.9969 | 0.9960 | 28 s | CPU |
| **DistilBERT (fine-tuned, 1 epoch)** | **0.9993** | **0.9991** | **0.9994** | **0.9992** | 58 min | GTX 1650 4 GB, fp16 |

DistilBERT confusion matrix on the test split:

|              | pred fake | pred real |
|---|---:|---:|
| **true fake** | 3,518 | 3 |
| **true real** | 2 | 3,211 |

Just **5 misclassifications out of 6,734** test articles.

> Why baselines are also very strong: this dataset has stylistic giveaways (formatting, source phrasing, byline patterns) that even bag-of-words models pick up easily. The transformer still wins, but the headline takeaway is: **on this corpus the problem is easy; the harder open question is generalization to other news distributions** — see "Limitations" below.

Confusion matrices for every model and a comparison bar chart are in [`reports/figures/`](reports/figures/) (regenerate with `python -m src.evaluate`).

---

## Hardware

| Profile | GPU | VRAM | Settings |
|---|---|---|---|
| **Local (this repo's defaults)** | NVIDIA GTX 1650 | 4 GB | `batch_size=16`, `grad_accum=2` (effective 32), `fp16=true`, `max_length=128`, 1 epoch |
| **Colab T4 (free tier)** | NVIDIA T4 | 16 GB | `batch_size=32`, `grad_accum=1`, `fp16=true`, `max_length=256`, 2 epochs (notebook overrides config) |
| **CPU only** | — | — | Baseline runs fine. Transformer training is impractical (hours+); CPU inference is fine. |

The DistilBERT script auto-detects CUDA. fp16 is enabled only when CUDA is present.

---

## Repository layout

```
fake-news-detection-nlp/
├── README.md
├── LICENSE                       # MIT
├── requirements.txt              # CPU-installable; transformers also work on GPU
├── requirements-gpu.txt          # PyTorch CUDA wheels (install before requirements.txt)
├── config/
│   └── config.yaml               # all hyperparameters, paths, splits in one place
├── data/                         # gitignored; generated locally
│   ├── raw/                      # Kaggle CSVs land here
│   └── processed/                # train.csv, val.csv, test.csv
├── notebooks/
│   └── colab_train.ipynb         # one-click T4 path
├── src/
│   ├── utils.py                  # config loader, seeding, paths
│   ├── data/
│   │   ├── download.py           # kagglehub pull -> data/raw
│   │   └── preprocess.py         # clean + stratified train/val/test split
│   ├── models/
│   │   ├── baseline.py           # TF-IDF + LR/SVM/NB pipelines
│   │   └── transformer.py        # DistilBERT loader
│   ├── train_baseline.py         # train + eval + save metrics for classical models
│   ├── train_transformer.py      # fine-tune DistilBERT (fp16, grad-accum)
│   ├── evaluate.py               # confusion matrices + comparison plot
│   └── predict.py                # CLI prediction
├── app/
│   └── streamlit_app.py          # web demo
├── scripts/
│   └── run_all.sh                # download -> preprocess -> train all -> evaluate
├── tests/
│   └── test_preprocess.py
├── reports/
│   ├── metrics/                  # JSON outputs from training
│   └── figures/                  # PNGs from evaluate.py
└── models/                       # gitignored; trained artifacts land here
```

---

## Setup

### 1. Clone

```bash
git clone <your-fork-url> fake-news-detection-nlp
cd fake-news-detection-nlp
```

### 2. (Recommended) virtual environment

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

**CPU-only or Colab:**

```bash
pip install -r requirements.txt
```

**Local GPU (GTX 1650 / any NVIDIA card):** install CUDA-built PyTorch first.

```bash
pip install -r requirements-gpu.txt --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
```

Verify GPU is visible:

```bash
python -c "import torch; print('cuda:', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else '')"
```

### 4. Kaggle credentials

`kagglehub` needs an API token to download the dataset.

1. Go to <https://www.kaggle.com/settings> → **Create New API Token** → downloads `kaggle.json`.
2. Place it at `~/.kaggle/kaggle.json` and `chmod 600` it:

```bash
mkdir -p ~/.kaggle
mv ~/Downloads/kaggle.json ~/.kaggle/kaggle.json
chmod 600 ~/.kaggle/kaggle.json
```

---

## Run the full pipeline

One-shot (download → preprocess → baseline → DistilBERT → plots):

```bash
bash scripts/run_all.sh
```

Or step-by-step:

```bash
python -m src.data.download         # downloads ~41 MB to data/raw/
python -m src.data.preprocess       # writes data/processed/{train,val,test}.csv
python -m src.train_baseline        # ~1 min on CPU; writes models/baseline/ + metrics
python -m src.train_transformer     # GPU strongly recommended; writes models/distilbert/
python -m src.evaluate              # writes reports/figures/
```

### Predict from the CLI

```bash
python -m src.predict --text "Breaking: scientists confirm ..."           # uses DistilBERT
python -m src.predict --text "..." --model baseline                        # uses Linear SVM
python -m src.predict --file path/to/article.txt --model transformer
```

### Streamlit demo

```bash
streamlit run app/streamlit_app.py
```

The sidebar lets you switch between the trained baseline and the trained DistilBERT model.

### Run on Colab (free T4)

Open [`notebooks/colab_train.ipynb`](notebooks/colab_train.ipynb) in Colab, set Runtime → T4 GPU, and run all cells. The notebook clones the repo, installs deps, downloads data, trains both models, and shows plots.

---

## Configuration

All knobs live in [`config/config.yaml`](config/config.yaml):

- `split.*` — ratios, random seed, stratification.
- `preprocess.*` — text-cleaning toggles, minimum length filter.
- `baseline.*` — vectorizer settings, which classical models to train.
- `transformer.*` — model name, `batch_size`, `grad_accum_steps`, `epochs`, `learning_rate`, `fp16`, `max_length`.

Defaults are tuned for the GTX 1650 (4 GB). Bump `batch_size` to 32+ on Colab T4 / any 8 GB+ GPU.

---

## Tests

```bash
python -m pytest tests/ -q
```

Covers text-cleaning behavior (URL/HTML stripping, lowercasing, punctuation, non-string inputs).

---

## Reproducibility notes

- All random seeds are pinned (`split.random_state`, `transformer.seed`).
- DistilBERT uses `load_best_model_at_end=True` based on validation F1.
- Test split is touched **only** at final evaluation — never during training, hyperparameter selection, or early stopping.

---

## Limitations & honest caveats

- This Kaggle dataset has known stylistic shortcuts that make near-perfect scores possible with n-gram features. **Do not assume these scores generalize** to live news, satire sites, or articles outside the dataset distribution. Cross-domain evaluation (e.g. on LIAR or FakeNewsNet) is left as future work.
- Fake-news detection is a hard problem in general. Models in this repo learn correlations in this corpus; they are not a fact-checking system.
- The transformer is a base DistilBERT (no domain-adaptive pretraining). Larger or domain-pretrained models would likely do better on harder out-of-distribution data, at the cost of needing more VRAM.

---

## License

[MIT](LICENSE).

## Citation

If you use this code, please cite the underlying ISOT dataset:

> Ahmed H, Traore I, Saad S. (2018). _Detecting opinion spams and fake news using text classification_, Security and Privacy. (Source dataset re-hosted on Kaggle by `emineyetm`.)
