# app.py
import streamlit as st
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score

# =======================
# Page setup
# =======================
st.set_page_config(
    page_title="✈️ Airfoil Sound Prediction",
    page_icon="🛩️",
    layout="centered"
)

st.markdown(
    """
    <style>
    .stApp {background: linear-gradient(to right, #a1c4fd, #c2e9fb);}
    .stButton>button {background-color:#0d47a1;color:white;font-weight:bold;border-radius:10px;padding:10px 20px;}
    .prediction-card {background: #ffefba; padding: 20px; border-radius: 15px; text-align:center; font-size:1.5em; font-weight:bold;}
    </style>
    """,
    unsafe_allow_html=True
)

st.title("✈️ Airfoil Sound Prediction App")
st.markdown("Predict the **scaled sound pressure level** (dB) of an airfoil using input parameters.")

# =======================
# Load dataset
# =======================
DATA_URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/00291/airfoil_self_noise.dat"
columns = ['Frequency', 'Angle_of_attack', 'Chord_length', 'Velocity', 'Displacement_thickness', 'Sound_level']
df = pd.read_csv(DATA_URL, sep='\t', names=columns)

# =======================
# Sidebar inputs
# =======================
st.sidebar.header("🛠 Input Parameters")

frequency = st.sidebar.slider("Frequency (Hz)", int(df['Frequency'].min()), int(df['Frequency'].max()), int(df['Frequency'].mean()))
aoa = st.sidebar.slider("Angle of Attack (deg)", float(df['Angle_of_attack'].min()), float(df['Angle_of_attack'].max()), float(df['Angle_of_attack'].mean()))
chord = st.sidebar.slider("Chord Length (m)", float(df['Chord_length'].min()), float(df['Chord_length'].max()), float(df['Chord_length'].mean()))
velocity = st.sidebar.slider("Velocity (m/s)", float(df['Velocity'].min()), float(df['Velocity'].max()), float(df['Velocity'].mean()))
thickness = st.sidebar.slider("Displacement Thickness (m)", float(df['Displacement_thickness'].min()), float(df['Displacement_thickness'].max()), float(df['Displacement_thickness'].mean()))

input_data = pd.DataFrame({
    'Frequency': [frequency],
    'Angle_of_attack': [aoa],
    'Chord_length': [chord],
    'Velocity': [velocity],
    'Displacement_thickness': [thickness]
})

# =======================
# Train Random Forest model (in-app)
# =======================
X = df.drop('Sound_level', axis=1)
y = df['Sound_level']

model = RandomForestRegressor(n_estimators=100, random_state=42)
model.fit(X, y)

# =======================
# Prediction
# =======================
prediction = model.predict(input_data)[0]

st.markdown(f"""
<div class="prediction-card">
🔊 Predicted Sound Pressure Level: <span style='color:#0d47a1'>{prediction:.2f} dB</span>
</div>
""", unsafe_allow_html=True)

# =======================
# Model performance (on full dataset for demo)
# =======================
y_pred = model.predict(X)
mse = mean_squared_error(y, y_pred)
r2 = r2_score(y, y_pred)

st.subheader("📊 Model Performance (Demo)")
st.write(f"Mean Squared Error: {mse:.2f}")
st.write(f"R² Score: {r2:.2f}")

# Clear inputs button
if st.button("Clear Inputs"):
    st.experimental_rerun()
