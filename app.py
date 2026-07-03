import streamlit as st
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier

# Load dataset
data = pd.read_csv("crop_data.csv")
data.columns = data.columns.str.strip()

# Train model
X = data.drop("crop", axis=1)
y = data["crop"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = RandomForestClassifier(random_state=42)
model.fit(X_train, y_train)

# Web App
st.set_page_config(page_title="Smart Agriculture AI", page_icon="🌱")

st.title("🌱 Smart Agriculture AI")
st.write("### Crop Recommendation System")

n = st.number_input("Nitrogen (N)", min_value=0.0)
p = st.number_input("Phosphorus (P)", min_value=0.0)
k = st.number_input("Potassium (K)", min_value=0.0)
temp = st.number_input("Temperature (°C)", min_value=0.0)
hum = st.number_input("Humidity (%)", min_value=0.0)
rain = st.number_input("Rainfall (mm)", min_value=0.0)

if st.button("Predict Crop"):
    sample = pd.DataFrame(
        [[n, p, k, temp, hum, rain]],
        columns=["N", "P", "K", "temperature", "humidity", "rainfall"],
    )

    prediction = model.predict(sample)

    st.success(f"🌾 Recommended Crop: {prediction[0]}")