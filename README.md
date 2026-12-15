# Machine Learning Project

A complete machine-learning project containing three tasks: numerical regression, image classification and clustering, and Arabic text classification. The project includes Jupyter notebooks, trained models, a NumPy implementation of linear regression, and a Streamlit GUI.

## Table of Contents

- [Project Overview](#project-overview)
- [Project Structure](#project-structure)
- [Results Summary](#results-summary)
- [Part A: Car Price Regression](#part-a-car-price-regression)
- [Part B: Flower Image Classification](#part-b-flower-image-classification)
- [Part C: Arabic News Classification](#part-c-arabic-news-classification)
- [Bonus: Linear Regression from Scratch](#bonus-linear-regression-from-scratch)
- [Streamlit GUI](#streamlit-gui)
- [Installation](#installation)
- [Running the Project](#running-the-project)
- [Datasets](#datasets)

## Project Overview

| Task | Dataset | Main models | Evaluation |
|---|---|---|---|
| Numerical | Car price dataset | Linear Regression, KNN Regressor | MAE, RMSE, R-squared |
| Images | Flowers Recognition | Logistic Regression, KNN, Soft Voting Ensemble, K-Means | Accuracy, classification report, silhouette score |
| Arabic text | SANAD | Logistic Regression, Linear SVM | Accuracy, macro precision/recall/F1 |

## Project Structure

```text
Machine-Learning-Project-dev/
├── bonus/
│   └── numpy-LR-implementation.py
├── data/
│   ├── part_a_cars/
│   │   └── car_price_dataset.csv
│   ├── part_b_flowers/                 
│   └── part_c_sanad/                    
├── gui/
│   ├── app.py
│   └── utils.py
├── models/
│   ├── part_a/
│   │   ├── prep-taskA.joblib
│   │   ├── LinearRegression-taskA.pkl
│   │   └── KNN-taskA.pkl
│   ├── part_b/                          
│   │   ├── feature_extractor.joblib    
│   │   ├── logreg_model.joblib
│   │   ├── flower_classes.joblib
│   │   ├── knn_model.joblib
│   │   ├── kmeans_model.joblib
│   │   ├── kmeans_mapping.joblib
│   │   ├── ensemble_model.joblib
│   │   └── processed_data.npz           
│   └── part_c/
│       ├── tfidf_vectorizer.joblib
│       ├── label_encoder.joblib
│       ├── prepared_splits.joblib       
│       ├── logistic_regression_model.joblib
│       ├── lr_results.joblib
│       ├── linear_svm_model.joblib
│       └── linear_svm_results.txt
├── part_a_numerical/
├── part_b_Images/
├── part_c_text/
├── requirements.txt
└── README.md
```

## Results Summary

- **Car price prediction:** KNN (`k=2`) outperformed Linear Regression on the test set.
  - KNN: MAE `2781.40`, RMSE `4436.17`, R-squared `0.9215`
  - Linear Regression: MAE `4941.71`, RMSE `6898.03`, R-squared `0.8102`
- **Flower classification:** the tuned Logistic Regression achieved `69.91%` test accuracy, while KNN achieved `61.27%`.
- **Flower ensemble:** the Soft Voting ensemble achieved `66.67%` test accuracy in `ensemble.ipynb`, compared with `68.67%` for Logistic Regression and `58.95%` for KNN on the same test split.
- **K-Means clustering:** achieved `33.80%` mapped test accuracy with a silhouette score of `0.0136`.
- **Arabic news classification:** Linear SVM achieved `97.98%` test accuracy, while Logistic Regression achieved `97.89%` (a gap of about 6 articles out of 6,823, so the two models are effectively tied).
- **Linear Regression from scratch:** the NumPy gradient-descent implementation produces weights, bias, and MSE close to scikit-learn's implementation.

## Part A: Car Price Regression

The car dataset contains 11,914 records and 16 attributes. The target variable is `MSRP`, the manufacturer's suggested retail price.

### Preprocessing

- Removed duplicate records.
- Removed extreme `MSRP` outliers using the IQR rule.
- Excluded `Model` because it contains too many unique values.
- Excluded `Market Category` because of extensive missing data.
- Used median imputation and standardization for numerical features.
- Used most-frequent imputation and one-hot encoding for categorical features.
- Split the data into **70% training, 15% validation, and 15% test**.

### Models

- Linear Regression
- KNN Regression, with `k` selected using validation RMSE
- Comparison metrics: MAE, RMSE, and R-squared

### Notebooks and Saved Files

Notebook:

```text
part_a_numerical/car_price_regression_analysis.ipynb
```

Saved preprocessor and models:

```text
models/part_a/prep-taskA.joblib
models/part_a/LinearRegression-taskA.pkl
models/part_a/KNN-taskA.pkl
```

## Part B: Flower Image Classification

This task uses the Kaggle Flowers Recognition dataset (4,317 images, 5 classes: daisy, dandelion, rose, sunflower, tulip). Every image is resized to 128x128 and described by **HSV color histograms** (computed on 6 regions: the whole image, the center crop and the four quadrants) and **Local Binary Pattern (LBP) texture histograms** (3 scales), giving **1,206 features** per image. The features are standardized (scaler fitted on the training split only) and used for supervised classification and unsupervised clustering.

### Workflow

1. Run `01_eda_preprocessing.ipynb`.
2. Resize and preprocess the flower images.
3. Extract HSV color histograms and LBP texture histograms (1,206 features).
4. Create stratified train, validation, and test splits.
5. Tune and train Logistic Regression.
6. Run `02_classification_kmeans.ipynb`.
7. Train and evaluate KNN and K-Means.
8. Run `ensemble.ipynb` to combine Logistic Regression and KNN with soft voting.
9. Save the processed features and trained models.

### Results

| Model | Test result |
|---|---:|
| Logistic Regression (`C=0.01`) | `69.91%` accuracy |
| KNN (`k=15`) | `61.27%` accuracy |
| K-Means (`k=5`) | `33.80%` mapped test accuracy |

### Soft Voting Ensemble

`ensemble.ipynb` loads the processed train/test split and the trained Logistic Regression and KNN models. It combines both models using scikit-learn's `VotingClassifier` with `voting="soft"`:

- Logistic Regression with `C=0.003`
- KNN with `n_neighbors=11`
- The ensemble averages the class probabilities predicted by both models

On the test split used in the ensemble notebook (`648` images):

| Model | Test accuracy |
|---|---:|
| Logistic Regression | `68.67%` |
| KNN | `58.95%` |
| Soft Voting Ensemble | `66.67%` |

The ensemble achieved a macro precision of `0.66`, macro recall of `0.66`, and macro F1-score of `0.66`. Sunflower was the strongest class (F1 `0.79`), while daisy and rose were the weakest (F1 `0.59` and `0.57`, respectively). It did not outperform the standalone Logistic Regression on this run, but it produced a result closer to Logistic Regression than to KNN.

The notebook saves:

```text
models/part_b/ensemble_model.joblib
```

The K-Means silhouette score is `0.0136`, indicating substantial overlap between the extracted features and weak natural cluster separation. Its confusion matrix is also highly concentrated, so the mapped K-Means result should be interpreted as an unsupervised baseline rather than a flower classifier.

The Logistic Regression notebook saves `processed_data.npz` (the standardized features and labels, used by notebook 02) and the following files under `models/part_b/`:

```text
feature_extractor.joblib
logreg_model.joblib
flower_classes.joblib
```

The classification and clustering notebook saves:

```text
knn_model.joblib
kmeans_model.joblib
kmeans_mapping.joblib
```

## Part C: Arabic News Classification

This task uses the SANAD Arabic news dataset. Articles are grouped into Culture, Finance, Medical, Politics, Religion, Sports, and Tech categories.

### Text Processing

- Removed HTML tags and URLs.
- Removed digits and non-Arabic/English symbols.
- Normalized Arabic letters, including Alef and Yaa variants.
- Removed Arabic and English stopwords.
- Removed duplicate and empty texts.
- Applied TF-IDF vectorization.
- Split the data into **70% training, 15% validation, and 15% test**.
- Used stratified sampling and fit preprocessing only on training data.

### Text Notebooks

1. `01_eda_and_split.ipynb` - cleaning, exploratory analysis, split creation, TF-IDF and label encoding.
2. `02_logistic_regression.ipynb` - Logistic Regression tuning and test evaluation.
3. `03_linear_svm_comparison.ipynb` - Linear SVM tuning, model comparison, and saved predictions.

### Classification Results

| Model | Validation accuracy | Test accuracy |
|---|---:|---:|
| Logistic Regression (`C=10.0`) | `97.77%` | `97.89%` |
| Linear SVM (`C=1`) | `97.89%` | `97.98%` |

Linear SVM is marginally higher on both validation and test accuracy and is used as the default "best" model in the GUI, but the difference (0.09 percentage points, about 6 test articles) is too small to claim a real superiority. The best `C` of Logistic Regression is the largest value of its grid, so a wider grid could still help slightly.

### Saved Part C Files

```text
models/part_c/tfidf_vectorizer.joblib
models/part_c/label_encoder.joblib
models/part_c/prepared_splits.joblib
models/part_c/logistic_regression_model.joblib
models/part_c/lr_results.joblib
models/part_c/linear_svm_model.joblib
models/part_c/linear_svm_results.txt
```

## Bonus: Linear Regression from Scratch

`bonus/numpy-LR-implementation.py` implements linear regression using NumPy and gradient descent. It:

- generates synthetic data with noise;
- trains a custom gradient-descent model;
- trains scikit-learn's `LinearRegression`;
- compares weights, bias, and MSE;
- demonstrates that both implementations learn approximately the same solution.

Run it with:

```bash
python bonus/numpy-LR-implementation.py
```

## Streamlit GUI

The GUI is available in `gui/app.py` and provides three tabs:

- **Part A:** choose Linear Regression or KNN and enter car attributes for a predicted MSRP.
- **Part B:** upload a flower image and predict its class. This requires the image models under `models/part_b/`.
- **Part C:** enter Arabic text and choose Logistic Regression or Linear SVM.

Run the GUI from the project root:

```bash
streamlit run gui/app.py
```

Part A uses the saved Part A models and reads `data/part_a_cars/car_price_dataset.csv` to build the dropdown options. Part C uses the saved TF-IDF vectorizer, label encoder, Logistic Regression model, and Linear SVM model. Part B uses the artifacts created by the first image notebook (`feature_extractor`, `logreg_model`, `flower_classes`). If a saved model is missing, the tab shows a message telling you which notebook to run instead of crashing. The GUI never retrains.

## Installation

Create and activate a virtual environment, then install dependencies:

```bash
python -m venv .venv
```

Windows:

```bash
.venv\Scripts\activate
pip install -r requirements.txt
python -m nltk.downloader stopwords
```

Linux/macOS:

```bash
source .venv/bin/activate
pip install -r requirements.txt
python -m nltk.downloader stopwords
```

## Running the Project

Run every notebook from inside its own folder (the notebooks use relative paths such as `../data` and `../models`). Start with the numerical task:

```bash
jupyter notebook part_a_numerical/car_price_regression_analysis.ipynb
```

For flowers, download and extract the dataset so that the class folders are at `data/part_b_flowers/flowers/<class>/` (or directly `data/part_b_flowers/<class>/`), then run:

```bash
jupyter notebook part_b_Images/01_eda_preprocessing.ipynb
jupyter notebook part_b_Images/02_classification_kmeans.ipynb
```

For Arabic news, download and extract SANAD, place the category folders at `data/part_c_sanad/`, then run the notebooks in numerical order:

```bash
jupyter notebook part_c_text/01_eda_and_split.ipynb
jupyter notebook part_c_text/02_logistic_regression.ipynb
jupyter notebook part_c_text/03_linear_svm_comparison.ipynb
```

## Datasets

### Included

- `data/part_a_cars/car_price_dataset.csv`

### Download Required

- **Flowers Recognition:** https://www.kaggle.com/datasets/alxmamaev/flowers-recognition
- **SANAD:** https://www.kaggle.com/datasets/haithemhermessi/sanad-dataset

The flower images and SANAD articles are not committed (see `.gitignore`); after downloading, organize them in the folders described above. The car dataset is committed because the GUI needs it.

### What must be committed to GitHub

The GUI loads saved models and never retrains, so the `models/` folder must be committed (everything except the two large regenerable files `models/part_c/prepared_splits.joblib` and `models/part_b/processed_data.npz`, which are git-ignored).

## Known limitations

- Part B: the hand-crafted HSV/LBP features limit accuracy (about 70% for Logistic Regression); sunflower is the strongest class, while daisy and rose remain more difficult. K-Means (`33.80%` mapped accuracy, silhouette `0.0136`) does not recover the flower species effectively.
- Part A: the IQR outlier filter is applied before the train/validation/test split, and `k=2` is a very small neighbourhood on a dataset with many near-duplicate rows, so the KNN score may be optimistic.
- The NumPy bonus compares the two implementations on synthetic data (training error only).
