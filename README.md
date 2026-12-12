# Machine-Learning-Project

This project contains three machine-learning tasks: numerical prediction of
vehicle CO2 emissions, flower image classification, and Arabic news
classification.

## Part A: Vehicle CO2 emissions

The vehicle fuel-consumption dataset is included at
`data/part_a_cars/FuelConsumptionCo2.csv` (1,067 vehicle records). The task is
to predict `CO2EMISSIONS` from the other vehicle and fuel-consumption
attributes; the notebook excludes the `MODEL` column.

Run `part_a_numerical/numerical_models.ipynb` to inspect and prepare the data,
encode categorical features, split it into training, validation, and test
sets, and compare linear regression with K-nearest-neighbors regression. The
notebook selects the KNN neighbor count using validation RMSE and reports
RMSE, MAE, and R-squared on the test set. It saves the trained models as
`LinearRegression-taskA.pkl` and `KNN-taskA.pkl`. The repository includes the
linear regression model at `models/part_a/LinearRegression-taskA.pkl`.

## Part B: Flowers dataset

Download the [Flowers Recognition dataset from Kaggle](https://www.kaggle.com/datasets/alxmamaev/flowers-recognition).
Place the extracted flower-class folders under `data/part_b_flowers/` and set
`DATA_DIR` in `part_b_Images/01_eda_preprocessing.ipynb` to the directory
containing those folders.

Run `part_b_Images/01_eda_preprocessing.ipynb` first. It resizes images,
extracts HOG and HSV color-histogram features, creates stratified
training/validation/test splits, and trains a logistic-regression classifier.
It also creates `processed_data.npz`, which is required by
`part_b_Images/02_classification_kmeans.ipynb`. The second notebook evaluates
K-nearest-neighbors classification and K-means clustering. The notebooks save
their trained models and supporting artifacts under `models/part_b/`.

## Part C: Arabic news classification (SANAD)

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
is ignored by Git; the Part A CSV is committed separately.

Run `part_c_text/01_eda_and_split.ipynb` to explore the articles, remove empty
texts and exact duplicates, clean the Arabic text, and create stratified
training/validation/test splits (70%/15%/15%). It fits the label encoder and
TF-IDF vectorizer on the training data, then transforms the validation and
test data to avoid data leakage. The outputs are saved under `models/part_c/`:

- `tfidf_vectorizer.joblib`: fitted TF-IDF vectorizer.
- `label_encoder.joblib`: mapping between category names and numeric labels.
- `prepared_splits.joblib`: TF-IDF features and encoded labels for all splits.

`part_c_text/03_linear_svm_comparison.ipynb` tunes and evaluates a Linear SVM
using those prepared splits and saves `linear_svm_model.joblib` and its
evaluation results. The recorded test accuracy is 98.04%.
`part_c_text/02_logistic_regression.ipynb` is currently empty.

## GUI

`gui/app.py` is a Streamlit application with tabs for the three tasks. The
Part A and Part B tabs are placeholders. The Part C tab is not fully wired to
the models currently included: it expects `best_model.joblib` and
`logistic_regression_model.joblib`, while the repository currently contains
the Linear SVM model only.
