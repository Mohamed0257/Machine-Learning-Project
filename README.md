# Machine-Learning-Project

## Dataset

The SANAD dataset is not included in this repository because of its size.
Download it from [Kaggle](https://www.kaggle.com/datasets/haithemhermessi/sanad-dataset)
and extract the category folders under `data/part_c_sanad/`.

The notebooks expect this structure:

```text
data/
└── part_c_sanad/
    ├── Culture/
    ├── Finance/
    ├── Medical/
    ├── Politics/
    ├── Religion/
    ├── Sports/
    └── Tech/
```

Each category folder should contain its `.txt` articles. The `data/` directory
is ignored by Git and must be downloaded separately.

## Part C: Text preprocessing

Run `part_c_text/01_eda_and_split.ipynb` to load and explore the SANAD articles,
remove empty texts and exact duplicates, clean the Arabic text, and create
stratified train/validation/test splits (70%/15%/15%). The notebook fits the
label encoder and TF-IDF vectorizer on the training data, then transforms the
validation and test data to avoid data leakage.

The notebook saves its outputs under `models/part_c/`:

- `tfidf_vectorizer.joblib`: fitted TF-IDF vectorizer.
- `label_encoder.joblib`: category-to-label mapping.
- `prepared_splits.joblib`: TF-IDF features and encoded labels for all splits.