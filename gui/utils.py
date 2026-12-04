import os
import sys
import joblib

# Find the main project root folder (one folder up from gui/)
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(CURRENT_DIR)

# Add the main project root to Python's import path so we can import from part_c_text
if PROJECT_ROOT not in sys.path:
    sys.path.append(PROJECT_ROOT)

from part_c_text.text_cleaner import clean_text

MODELS_DIR = os.path.join(PROJECT_ROOT, "models", "part_c")


def load_part_c_models(model_name="best"):
    """
    Load the saved TF-IDF vectorizer, label encoder, and trained model
    from models/part_c/ without retraining anything.
    model_name can be: "best", "logistic_regression", or "linear_svm".
    """
    vectorizer_path = os.path.join(MODELS_DIR, "tfidf_vectorizer.joblib")
    encoder_path = os.path.join(MODELS_DIR, "label_encoder.joblib")

    if model_name == "logistic_regression":
        model_path = os.path.join(MODELS_DIR, "logistic_regression_model.joblib")
    elif model_name == "linear_svm":
        model_path = os.path.join(MODELS_DIR, "linear_svm_model.joblib")
    else:
        model_path = os.path.join(MODELS_DIR, "best_model.joblib")

    vectorizer = joblib.load(vectorizer_path)
    label_encoder = joblib.load(encoder_path)
    model = joblib.load(model_path)

    return vectorizer, label_encoder, model


def predict_category(raw_text, model_name="best", vectorizer=None, label_encoder=None, model=None):
    """
    Clean a new Arabic article, transform it with the saved TF-IDF vectorizer,
    and return the predicted category name without retraining.
    """
    if not isinstance(raw_text, str) or raw_text.strip() == "":
        return "Empty text"

    # Load the saved artifacts if they were not already passed in
    if vectorizer is None or label_encoder is None or model is None:
        vectorizer, label_encoder, model = load_part_c_models(model_name)

    # 1. Clean the input text using the exact same cleaner used during training
    cleaned = clean_text(raw_text)
    if cleaned == "":
        return "No valid words left after cleaning"

    # 2. Convert text to TF-IDF features (transform ONLY, never fit!)
    text_features = vectorizer.transform([cleaned])

    # 3. Predict numeric class ID and convert back to original category name
    pred_id = model.predict(text_features)[0]
    predicted_label = label_encoder.inverse_transform([pred_id])[0]

    return predicted_label


if __name__ == "__main__":
    # Quick standalone test to verify prediction works without retraining
    sample_article = "فاز المنتخب الوطني لكرة القدم في المباراة النهائية بعد أداء رائع من اللاعبين."
    result = predict_category(sample_article)
    print("Predicted category:", result)