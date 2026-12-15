import os
import sys
import cv2
import joblib
import numpy as np
import pandas as pd
from functools import lru_cache
from PIL import Image
from skimage.feature import local_binary_pattern

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(CURRENT_DIR)

if PROJECT_ROOT not in sys.path:
    sys.path.append(PROJECT_ROOT)

from part_c_text.text_cleaner import clean_text

MODELS_DIR = os.path.join(PROJECT_ROOT, "models", "part_c")
PART_A_DATA_PATH = os.path.join(PROJECT_ROOT, "data", "part_a_cars", "car_price_dataset.csv")
PART_A_MODELS_DIR = os.path.join(PROJECT_ROOT, "models", "part_a")
PART_B_MODELS_DIR = os.path.join(PROJECT_ROOT, "models", "part_b")


@lru_cache(maxsize=None)
def load_artifact(path):
    """Load a saved model/preprocessor once and reuse it (the GUI never retrains)."""
    return joblib.load(path)


@lru_cache(maxsize=1)
def get_part_a_options():
    data = pd.read_csv(PART_A_DATA_PATH)
    cat_cols = [
        "Make",
        "Engine Fuel Type",
        "Transmission Type",
        "Driven_Wheels",
        "Vehicle Size",
        "Vehicle Style",
    ]
    options = {}
    for col in cat_cols:
        options[col] = sorted(data[col].dropna().unique().tolist())
    return options


def predict_msrp(values, model_name="knn"):
    prep = load_artifact(os.path.join(PART_A_MODELS_DIR, "prep-taskA.joblib"))
    row = pd.DataFrame([values])
    X_prepared = prep.transform(row)

    if model_name == "knn":
        model_path = os.path.join(PART_A_MODELS_DIR, "KNN-taskA.pkl")
    else:
        model_path = os.path.join(PART_A_MODELS_DIR, "LinearRegression-taskA.pkl")

    model = load_artifact(model_path)
    return float(model.predict(X_prepared)[0])


def extract_part_b_features(image):
    # Must stay identical to extract_features() in part_b_Images/01_eda_preprocessing.ipynb
    # (128x128 resize, HSV histograms on 6 regions + LBP at 3 scales = 1206 features).
    pil_image = Image.open(image).convert("RGB")
    b = np.array(pil_image.resize((128, 128)))
    hsv = cv2.cvtColor(b, cv2.COLOR_RGB2HSV)
    regions = [hsv, hsv[32:96, 32:96]] + [hsv[i:i + 64, j:j + 64] for i in (0, 64) for j in (0, 64)]
    color = [
        np.sqrt(
            cv2.calcHist([r], [0, 1, 2], None, [12, 4, 4], [0, 180, 0, 256, 0, 256]).ravel()
            / (r.size / 3)
        )
        for r in regions
    ]
    gray = cv2.cvtColor(b, cv2.COLOR_RGB2GRAY)
    texture = [
        np.sqrt(
            np.histogram(
                local_binary_pattern(gray, P, R, "uniform"),
                bins=P + 2,
                range=(0, P + 2),
            )[0]
            / gray.size
        )
        for P, R in [(8, 1), (16, 2), (24, 3)]
    ]
    return np.concatenate(color + texture).reshape(1, -1)


def predict_flower(image):
    features = extract_part_b_features(image)
    scaler = load_artifact(os.path.join(PART_B_MODELS_DIR, "feature_extractor.joblib"))
    features_scaled = scaler.transform(features)

    model = load_artifact(os.path.join(PART_B_MODELS_DIR, "logreg_model.joblib"))
    classes = load_artifact(os.path.join(PART_B_MODELS_DIR, "flower_classes.joblib"))
    pred_id = int(model.predict(features_scaled)[0])
    probabilities = model.predict_proba(features_scaled)[0]

    return classes[pred_id], float(np.max(probabilities))


def load_part_c_models(model_name="best"):
    vectorizer_path = os.path.join(MODELS_DIR, "tfidf_vectorizer.joblib")
    encoder_path = os.path.join(MODELS_DIR, "label_encoder.joblib")

    if model_name == "logistic_regression":
        model_path = os.path.join(MODELS_DIR, "logistic_regression_model.joblib")
    else:
        model_path = os.path.join(MODELS_DIR, "linear_svm_model.joblib")

    vectorizer = load_artifact(vectorizer_path)
    label_encoder = load_artifact(encoder_path)
    model = load_artifact(model_path)

    return vectorizer, label_encoder, model


def predict_category(raw_text, model_name="best", vectorizer=None, label_encoder=None, model=None):
    if not isinstance(raw_text, str) or raw_text.strip() == "":
        return "Empty text"

    if vectorizer is None or label_encoder is None or model is None:
        vectorizer, label_encoder, model = load_part_c_models(model_name)

    cleaned = clean_text(raw_text)
    if cleaned == "":
        return "No valid words left after cleaning"

    text_features = vectorizer.transform([cleaned])
    pred_id = model.predict(text_features)[0]
    return label_encoder.inverse_transform([pred_id])[0]