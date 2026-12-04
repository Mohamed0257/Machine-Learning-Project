import os
import sys
import streamlit as st

# Add the main project folder so Python finds gui/utils.py cleanly
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(CURRENT_DIR)
if PROJECT_ROOT not in sys.path:
    sys.path.append(PROJECT_ROOT)

from gui.utils import predict_category

st.set_page_config(page_title="ML Project GUI", layout="centered")
st.title("Machine Learning Project - GUI")

# 3 tabs for Parts A, B, and C as requested in the guidelines
tab_a, tab_b, tab_c = st.tabs(["Part A: Numerical", "Part B: Images", "Part C: Arabic Text"])

with tab_a:
    st.subheader("Part A: Numerical Prediction")
    st.info("Teammate will connect Part A saved model here.")

with tab_b:
    st.subheader("Part B: Image Classification")
    st.info("Teammate will connect Part B saved model here.")

with tab_c:
    st.subheader("Part C: Arabic News Classification (SANAD)")

    model_label = st.selectbox(
        "Choose a saved model:",
        ["Best Model", "Logistic Regression", "Linear SVM"],
    )

    if model_label == "Logistic Regression":
        selected_model = "logistic_regression"
    elif model_label == "Linear SVM":
        selected_model = "linear_svm"
    else:
        selected_model = "best"

    user_text = st.text_area(
        "Enter an Arabic news article:",
        height=180,
        placeholder="اكتب أو الصق خبراً باللغة العربية هنا...",
    )

    if st.button("Predict Category"):
        best_model_path = os.path.join(PROJECT_ROOT, "models", "part_c", "best_model.joblib")

        if not os.path.exists(best_model_path):
            st.error("Saved models not found! Please run notebooks 01, 02, and 03 first.")
        elif user_text.strip() == "":
            st.warning("Please type some Arabic text first.")
        else:
            prediction = predict_category(user_text, model_name=selected_model)
            st.success("Predicted Category: " + prediction)