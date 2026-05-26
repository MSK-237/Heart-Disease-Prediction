import streamlit as st
import pandas as pd
import pickle


st.title("Heart Disease Prediction")

st.write("This application predicts the risk of heart disease using Machine Learning.")


# Model ve scaler yükleme
model = pickle.load(open("heart_disease_model.pkl", "rb"))

scaler = pickle.load(open("scaler.pkl", "rb"))

feature_columns = pickle.load(open("feature_columns.pkl", "rb"))


# Kullanıcı girişleri
age = st.number_input("Age", 1, 100, 50)

sex = st.selectbox("Sex", [0, 1])

chest_pain_type = st.selectbox("Chest Pain Type", [1, 2, 3, 4])

resting_blood_pressure = st.number_input(
    "Resting Blood Pressure",
    80,
    220,
    120
)

serum_cholesterol = st.number_input(
    "Serum Cholesterol",
    100,
    600,
    240
)

fasting_blood_sugar = st.selectbox(
    "Fasting Blood Sugar",
    [0, 1]
)

resting_ecg = st.selectbox(
    "Resting Electrocardiographic Results",
    [0, 1, 2]
)

max_heart_rate = st.number_input(
    "Max Heart Rate",
    60,
    220,
    150
)

exercise_angina = st.selectbox(
    "Exercise Induced Angina",
    [0, 1]
)

oldpeak = st.number_input(
    "Oldpeak",
    0.0,
    10.0,
    1.0
)

st_segment = st.selectbox(
    "ST Segment",
    [1, 2, 3]
)

major_vessels = st.selectbox(
    "Major Vessels",
    [0, 1, 2, 3]
)

thal = st.selectbox(
    "Thal",
    [3, 6, 7]
)

# DataFrame oluşturma
input_data = pd.DataFrame({
    
    "age":[age],
    
    "sex ":[sex],
    
    "chest pain type":[chest_pain_type],
    
    "resting blood pressure":[resting_blood_pressure],
    
    "serum cholestoral":[serum_cholesterol],
    
    "fasting blood sugar":[fasting_blood_sugar],
    
    "resting electrocardiographic results":[resting_ecg],
    
    "max heart rate":[max_heart_rate],
    
    "exercise induced angina":[exercise_angina],
    
    "oldpeak":[oldpeak],
    
    "ST segment":[st_segment],
    
    "major vessels":[major_vessels],
    
    "thal":[thal]
})


# Feature sırasını eşitleme
input_data = input_data[feature_columns]

# Scaling
input_scaled = scaler.transform(input_data)


# Tahmin
if st.button("Predict", key="predict_button"):

    prediction = model.predict(input_scaled)
    probability = model.predict_proba(input_scaled)

    st.subheader("Prediction Result")

    if prediction[0] == 1:
        st.error("Heart Disease Risk: High")
    else:
        st.success("Heart Disease Risk: Low")

    st.write(
        "High Risk Probability:",
        round(probability[0][1] * 100, 2),
        "%"
    )