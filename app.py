import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os

# --- Resolve base path safely ---
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
model_dir = os.path.join(BASE_DIR, "model_artifacts")

# --- Load Model and Preprocessing Objects ---
@st.cache_resource
def load_artifacts():
    try:
        imputer = joblib.load(os.path.join(model_dir, 'imputer.pkl'))
        scaler = joblib.load(os.path.join(model_dir, 'scaler.pkl'))
        rf_model = joblib.load(os.path.join(model_dir, 'Random_Forest_SMOTE.pkl'))
        return imputer, scaler, rf_model
    except Exception as e:
        st.error(f"❌ Error loading model artifacts: {e}")
        st.stop()

imputer, scaler, rf_model = load_artifacts()

# --- Streamlit Layout ---
st.set_page_config(page_title="Income Tax Fraud Detection", layout="wide")
st.title("💳 Income Tax Fraud Detection Application")
st.markdown("---")

# --------------------------------------------------
# Column Mapping (UI name → Model column)
# --------------------------------------------------
feature_map = {
    "No. of source of income": "Column0",
    "Annual Income": "Column1",
    "Declared Tax Amount": "Column2",
    "Deduction Risk Score": "Column3",
    "Expense Anomaly Score": "Column4",
    "Investment Mismatch Score": "Column5",
    "Cash Transaction Risk": "Column6",
    "Business Loss Risk": "Column7",
    "Asset Underreporting Score": "Column8",
    "Refund Claim Risk": "Column9",
    "Compliance Risk Score": "Column10",
    "Income Variation Score": "Column11",
    "Previous Audit Flag": "Column12",
    "Penalty History Flag": "Column13",
    "High Value Transaction Count": "Column14",
    "Foreign Asset Disclosure Score": "Column15",
    "GST Mismatch Flag": "Column16",
    "Suspicious Deduction Flag": "Column17",
    "Shell Company Link Flag": "Column18",
    "Frequent ITR Revisions Flag": "Column19",
    "Cash Deposit Spike Flag": "Column20",
    "High Risk Industry Flag": "Column21"
}

model_columns = list(feature_map.values())

# --------------------------------------------------
# Sidebar Inputs
# --------------------------------------------------
st.sidebar.header("🧾 Taxpayer Input Details")
input_data = {}

for ui_name, col_name in feature_map.items():

    if col_name == "Column0":
        input_data[col_name] = st.sidebar.slider(ui_name, 0, 10, 5, step=1)

    elif col_name in ["Column1", "Column2"]:
        input_data[col_name] = st.sidebar.number_input(
            ui_name, min_value=0.0, value=100000.0, step=1000.0
        )

    elif col_name in [
        "Column12", "Column13", "Column16", "Column17",
        "Column18", "Column19", "Column20", "Column21"
    ]:
        input_data[col_name] = st.sidebar.radio(ui_name, [0, 1], horizontal=True)

    else:
        input_data[col_name] = st.sidebar.slider(
            ui_name, 0.0, 5.0, 2.5, step=0.5
        )

# --------------------------------------------------
# Input DataFrame
# --------------------------------------------------
input_df = pd.DataFrame([input_data])
input_df = input_df[model_columns].astype(float)

st.subheader("📊 User Input Summary")
st.dataframe(input_df.rename(columns={v: k for k, v in feature_map.items()}))
st.markdown("---")

# --------------------------------------------------
# Preprocessing
# --------------------------------------------------
X = imputer.transform(input_df)
X = scaler.transform(X)

# --------------------------------------------------
# Prediction
# --------------------------------------------------
st.subheader("🔍 Prediction Result")

if st.button("🚨 Predict Fraud"):

    probability = rf_model.predict_proba(X)[0][1]
    threshold = 0.30
    prediction = 1 if probability >= threshold else 0

    st.markdown("### 🌲 Random Forest (SMOTE)")

    if prediction == 1:
        st.error("🚨 **FRAUD DETECTED**")
    else:
        st.success("✅ **NOT FRAUD**")

    st.metric("Fraud Probability", f"{probability:.2%}")

st.markdown("---")
st.info(
    "Fraud detection is based on financial inconsistency, behavioural risk scores, "
    "and historical compliance flags — not on a single feature alone."
)