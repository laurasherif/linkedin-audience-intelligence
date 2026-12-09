
import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

# Load trained model
BASE_DIR = Path(__file__).resolve().parent
model = joblib.load(BASE_DIR / "linkedin_model.pkl")

# Application title
st.title("LinkedIn Audience Intelligence")

st.write("""
Predict whether an individual uses LinkedIn
based on demographic characteristics.
""")

# User inputs
income = st.selectbox("Income Level", range(1, 10), index=7)

education = st.selectbox("Education Level", range(1, 9), index=6)

parent = st.radio("Parent of a child under 18 at home?", ["Yes", "No"], index=1)

married = st.radio("Married?", ["Yes", "No"])

female = st.radio("Female?", ["Yes", "No"])

age = st.slider("Age", 18, 97, 42)

# Create customer profile
profile = pd.DataFrame({
    "income": [income],
    "education": [education],
    "parent": [1 if parent == "Yes" else 0],
    "married": [1 if married == "Yes" else 0],
    "female": [1 if female == "Yes" else 0],
    "age": [age]
})

profile = profile[model.feature_names_in_]

# Generate predictions
prediction = model.predict(profile)[0]

probability = model.predict_proba(profile)[0][1]

# Display results
st.header("Prediction Results")

st.metric(
    "Estimated Probability of LinkedIn Usage",
    f"{probability:.2%}"
)

if prediction == 1:
    st.success("Predicted Classification: LinkedIn User")
else:
    st.info("Predicted Classification: Non-User")

st.progress(float(probability))

st.caption("Model estimates may not reflect calibrated population probabilities.")
