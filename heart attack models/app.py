import streamlit as st
import pandas as pd
import joblib

# Load the model and scaler
model = joblib.load("heart_model.pkl")
scaler = joblib.load("scaler.pkl")

st.set_page_config(page_title="Heart Attack Predictor", page_icon="💓")
st.title("💓 Heart Attack Prediction App")
st.markdown("Enter patient data to predict the risk of a heart attack.")

def user_input():
    age = st.slider("Age", 20, 100, 50)
    gender = st.selectbox("Gender (0 = Female, 1 = Male)", [0, 1])
    heart_rate = st.slider("Heart Rate", 40, 200, 80)
    systolic_bp = st.slider("Systolic Blood Pressure", 80, 200, 120)
    diastolic_bp = st.slider("Diastolic Blood Pressure", 50, 130, 80)
    blood_sugar = st.selectbox("Blood Sugar (0 = Normal, 1 = High)", [0, 1])
    ckmb = st.number_input("CK-MB Level (ng/mL)", 0.0, 100.0, 1.0, step=0.1)
    troponin = st.number_input("Troponin Level (ng/mL)", 0.0, 100.0, 0.01, step=0.01)

    data = {
        "Age": age,
        "Gender": gender,
        "Heart rate": heart_rate,
        "Systolic blood pressure": systolic_bp,
        "Diastolic blood pressure": diastolic_bp,
        "Blood sugar": blood_sugar,
        "CK-MB": ckmb,
        "Troponin": troponin
    }
    return pd.DataFrame([data])

# Take input
input_df = user_input()

# Scale input
scaled_input = scaler.transform(input_df)

# Predict
prediction = model.predict(scaled_input)[0]
probability = model.predict_proba(scaled_input)[0][1]

# Display prediction
st.subheader("🔍 Prediction Result")
if prediction == 1:
    st.error(f"⚠️ High Risk of Heart Attack\n\nProbability: {probability:.2%}")
else:
    st.success(f"✅ Low Risk of Heart Attack\n\nProbability: {probability:.2%}")

st.markdown("---")
st.caption("Model: RandomForestClassifier | Dataset: Medicaldataset.csv")
