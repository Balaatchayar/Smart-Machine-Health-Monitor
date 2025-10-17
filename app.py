import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, ConfusionMatrixDisplay

# Title
st.title("Smart Machine Health Monitor")

# Load dataset
data = pd.read_csv("data/machine_data.csv")
st.subheader(" Machine Sensor Data")
st.dataframe(data)

# Split data
X = data[["temperature", "vibration", "pressure"]]
y = data["fail"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

# Train model
model = RandomForestClassifier()
model.fit(X_train, y_train)

# Predictions
y_pred = model.predict(X_test)

# Show evaluation
st.subheader("📈 Model Performance")
st.text(classification_report(y_test, y_pred))

# Confusion Matrix
fig, ax = plt.subplots()
ConfusionMatrixDisplay.from_estimator(model, X_test, y_test, ax=ax)
st.pyplot(fig)

# Prediction form
st.subheader("🔍 Predict Machine Failure")
temp = st.number_input("Temperature (°C)", min_value=0.0, max_value=200.0, value=75.0)
vib = st.number_input("Vibration (g)", min_value=0.0, max_value=1.0, value=0.03)
press = st.number_input("Pressure (psi)", min_value=0.0, max_value=100.0, value=35.0)

if st.button("Predict"):
    pred = model.predict([[temp, vib, press]])[0]
    if pred == 1:
        st.error("⚠️ Machine is likely to FAIL soon!")
    else:
        st.success("✅ Machine is running fine.")
