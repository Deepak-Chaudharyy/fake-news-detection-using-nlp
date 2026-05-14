# Data

This folder is gitignored. Files are produced locally by the pipeline.

```
data/
├── raw/          # original Kaggle CSVs (Fake.csv, True.csv)
└── processed/    # train.csv / val.csv / test.csv after cleaning + splitting
```

To populate:

```
python -m src.data.download
python -m src.data.preprocess
```

## Source

[Kaggle: emineyetm/fake-news-detection-datasets](https://www.kaggle.com/datasets/emineyetm/fake-news-detection-datasets)

Two CSVs, ~21k rows each: `Fake.csv` (label = 0) and `True.csv` (label = 1). Columns: `title`, `text`, `subject`, `date`.
