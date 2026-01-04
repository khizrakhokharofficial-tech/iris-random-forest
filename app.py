import streamlit as st
import joblib
import numpy as np

# Load trained model
MODEL_PATH = "iris_random_forest_model.joblib"
model = joblib.load(MODEL_PATH)

# Iris class labels
TARGET_NAMES = ["Setosa", "Versicolor", "Virginica"]

# App title
st.set_page_config(page_title="Iris Flower Prediction", layout="centered")
st.title("🌸 Iris Flower Species Prediction")
st.write("Enter the flower measurements to predict the Iris species.")

# Input fields
sepal_length = st.number_input(
    "Sepal Length (cm)", min_value=0.0, max_value=10.0, value=5.1
)
sepal_width = st.number_input(
    "Sepal Width (cm)", min_value=0.0, max_value=10.0, value=3.5
)
petal_length = st.number_input(
    "Petal Length (cm)", min_value=0.0, max_value=10.0, value=1.4
)
petal_width = st.number_input(
    "Petal Width (cm)", min_value=0.0, max_value=10.0, value=0.2
)

# Predict button
if st.button("Predict"):
    features = np.array([[sepal_length, sepal_width, petal_length, petal_width]])
    prediction = model.predict(features)[0]
    species = TARGET_NAMES[prediction]

    st.success(f"🌼 Predicted Iris Species: **{species}**")
