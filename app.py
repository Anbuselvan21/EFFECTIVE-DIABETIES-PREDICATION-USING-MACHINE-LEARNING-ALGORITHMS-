
import streamlit as st
import pandas as pd
import numpy as np
import joblib
from pathlib import Path

st.set_page_config(page_title="Diabetes Prediction", layout="centered")

MODEL_PATH = Path(__file__).parent / "models" / "diabetes_model.pkl"

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

model = load_model()

st.title("Diabetes Prediction Web App")
st.write("Upload a CSV for batch predictions or enter values for a single prediction.")

st.header("1) Batch prediction — upload CSV")
uploaded = st.file_uploader("Upload CSV file (must contain columns: Pregnancies,Glucose,BloodPressure,SkinThickness,Insulin,BMI,DiabetesPedigreeFunction,Age)", type=["csv"])
if uploaded is not None:
    try:
        df = pd.read_csv(uploaded)
        st.write("Preview:", df.head())
        if st.button("Run batch prediction"):
            X = df[["Pregnancies","Glucose","BloodPressure","SkinThickness","Insulin","BMI","DiabetesPedigreeFunction","Age"]]
            preds = model.predict(X)
            df["Prediction"] = np.where(preds==1, "Diabetic", "Non Diabetic")
            st.write(df)
            csv = df.to_csv(index=False).encode("utf-8")
            st.download_button("Download results as CSV", csv, file_name="predictions.csv", mime="text/csv")
    except Exception as e:
        st.error(f"Error reading file or running prediction: {e}")

st.header("2) Single input prediction")
pregnancies = st.number_input("Pregnancies", min_value=0, max_value=20, value=0)
glucose = st.number_input("Glucose", min_value=0.0, value=120.0)
bp = st.number_input("BloodPressure", min_value=0.0, value=70.0)
skin = st.number_input("SkinThickness", min_value=0.0, value=20.0)
insulin = st.number_input("Insulin", min_value=0.0, value=80.0)
bmi = st.number_input("BMI", min_value=0.0, value=25.0, format="%.1f")
ped = st.number_input("DiabetesPedigreeFunction", min_value=0.0, value=0.5, format="%.3f")
age = st.number_input("Age", min_value=1, max_value=120, value=40)

if st.button("Predict"):
    X_single = np.array([pregnancies, glucose, bp, skin, insulin, bmi, ped, age]).reshape(1, -1)
    pred = model.predict(X_single)[0]
    st.success("Prediction: **Diabetic**" if pred==1 else "Prediction: **Non Diabetic**")

st.markdown("---")
st.write("Sample input CSV is included in this package as `sample_input.csv`.")
