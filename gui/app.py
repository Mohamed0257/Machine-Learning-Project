import os
import sys
import streamlit as st

# Add the main project folder so Python finds gui/utils.py cleanly
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(CURRENT_DIR)
if PROJECT_ROOT not in sys.path:
    sys.path.append(PROJECT_ROOT)

from gui.utils import predict_category, predict_msrp, get_part_a_options, predict_flower

st.set_page_config(page_title="ML Project GUI", layout="centered")
st.title("Machine Learning Project - GUI")

# 3 tabs for Parts A, B, and C as requested in the guidelines
tab_a, tab_b, tab_c = st.tabs(["Part A: Numerical", "Part B: Images", "Part C: Arabic Text"])

with tab_a:
    st.subheader("Part A: Car Price (MSRP) Prediction")
    model_name = st.selectbox(
        "Choose model:",
        ["KNN", "Linear Regression"],
        key="part_a_model",
    )

    try:
        options = get_part_a_options()
    except FileNotFoundError:
        options = None
        st.error("Car dataset not found: data/part_a_cars/car_price_dataset.csv (needed to list the dropdown options).")

    if options is not None:
        car_make = st.selectbox("Make", options["Make"])
        year = st.number_input("Year", min_value=1990, max_value=2025, value=2015)
        fuel_type = st.selectbox("Engine Fuel Type", options["Engine Fuel Type"])
        engine_hp = st.number_input("Engine HP", min_value=50.0, max_value=1200.0, value=250.0)
        cylinders = st.number_input("Engine Cylinders", min_value=0.0, max_value=16.0, value=6.0)
        transmission = st.selectbox("Transmission Type", options["Transmission Type"])
        driven_wheels = st.selectbox("Driven Wheels", options["Driven_Wheels"])
        doors = st.number_input("Number of Doors", min_value=2.0, max_value=4.0, value=4.0)
        vehicle_size = st.selectbox("Vehicle Size", options["Vehicle Size"])
        vehicle_style = st.selectbox("Vehicle Style", options["Vehicle Style"])
        highway_mpg = st.number_input("Highway MPG", min_value=5, max_value=400, value=28)
        city_mpg = st.number_input("City MPG", min_value=5, max_value=200, value=19)
        popularity = st.number_input("Popularity", min_value=1, max_value=6000, value=1500)

        if st.button("Predict MSRP", key="predict_a"):
            values = {
                "Make": car_make,
                "Year": year,
                "Engine Fuel Type": fuel_type,
                "Engine HP": engine_hp,
                "Engine Cylinders": cylinders,
                "Transmission Type": transmission,
                "Driven_Wheels": driven_wheels,
                "Number of Doors": doors,
                "Vehicle Size": vehicle_size,
                "Vehicle Style": vehicle_style,
                "highway MPG": highway_mpg,
                "city mpg": city_mpg,
                "Popularity": popularity,
            }
            try:
                prediction = predict_msrp(
                    values,
                    model_name="knn" if model_name == "KNN" else "linear_regression",
                )
            except FileNotFoundError:
                st.error("Part A models not found in models/part_a/. Run part_a_numerical/car_price_regression_analysis.ipynb first.")
            else:
                st.success(f"Predicted MSRP: ${prediction:,.2f}")
        
with tab_b:
    st.subheader("Part B: Image Classification")
    uploaded_image = st.file_uploader(
        "Upload a flower image",
        type=["jpg", "jpeg", "png"],
        key="part_b_image",
    )
    if uploaded_image:
        st.image(uploaded_image, caption="Uploaded flower", width="stretch")

    if st.button("Predict Flower", key="predict_b"):
        if uploaded_image is None:
            st.warning("Please upload a flower image first.")
        else:
            try:
                flower, confidence = predict_flower(uploaded_image)
            except FileNotFoundError:
                st.error("Part B models not found in models/part_b/. Run part_b_Images/01_eda_preprocessing.ipynb first.")
            else:
                st.success(f"Predicted flower: {flower}")
                st.caption(f"Confidence: {confidence:.2%}")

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
        model_filenames = {
            "best": "linear_svm_model.joblib",
            "logistic_regression": "logistic_regression_model.joblib",
            "linear_svm": "linear_svm_model.joblib",
        }
        selected_model_path = os.path.join(
            PROJECT_ROOT, "models", "part_c", model_filenames[selected_model]
        )

        if not os.path.exists(selected_model_path):
            st.error(f"{model_label} model not found. Train it first or choose an available model.")
        elif user_text.strip() == "":
            st.warning("Please type some Arabic text first.")
        else:
            prediction = predict_category(user_text, model_name=selected_model)
            st.success("Predicted Category: " + prediction)