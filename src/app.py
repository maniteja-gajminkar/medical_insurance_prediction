# app.py
# ---------------------------------------
# Very simple Streamlit app to load your
# saved joblib pipeline and predict one
# insurance charge from form inputs.

import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

# ===== 1) Where is the saved model? =====
# We try to reuse your project config first.
try:
    from src.config import PIPELINE_PATH as CFG_PIPELINE_PATH
    MODEL_PATH = CFG_PIPELINE_PATH
except Exception:
    # fallback if config import fails
    MODEL_PATH = Path("models/insurance_pipeline.joblib")

# ===== 2) Streamlit page setup =====
st.set_page_config(page_title="Medical Insurance Predictor", page_icon="💊")
st.title("💊 Medical Insurance Charge Predictor (Beginner)")

st.write(
    "Enter the details below and click **Predict**. "
    "This uses the model you trained and saved as a `.joblib` pipeline."
)

# ===== 3) Load the saved pipeline =====
@st.cache_resource
def load_pipeline(path: Path):
    if not Path(path).exists():
        st.error(f"Model not found at: {path}. Train first to create it.")
        st.stop()
    return joblib.load(path)

pipe = load_pipeline(MODEL_PATH)
st.caption(f"Model loaded from: `{MODEL_PATH}`")

# ===== 4) (Optional) tiny cleanup to avoid YAML/typo issues =====
def normalize_inputs(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    # map booleans to text for smoker if someone passes True/False
    if "smoker" in df.columns:
        df["smoker"] = df["smoker"].replace({True: "yes", False: "no"})
    # make text fields lowercase and trimmed
    for col in ["sex", "smoker", "region"]:
        if col in df.columns:
            df[col] = df[col].astype(str).str.strip().str.lower()
    return df

# ===== 5) Simple input form =====
with st.form("single_prediction_form"):
    col1, col2 = st.columns(2)

    with col1:
        age = st.number_input("Age", min_value=0, max_value=100, value=30, step=1)
        bmi = st.number_input("BMI", min_value=10.0, max_value=60.0, value=27.5, step=0.1)
        children = st.number_input("Children", min_value=0, max_value=10, value=1, step=1)

    with col2:
        sex = st.selectbox("Sex", ["male", "female"])
        smoker = st.selectbox("Smoker", ["yes", "no"])
        region = st.selectbox("Region", ["northeast", "northwest", "southeast", "southwest"])

    submit = st.form_submit_button("Predict")

# ===== 6) Predict when user clicks =====
if submit:
    row = pd.DataFrame([{
        "age": age,
        "bmi": bmi,
        "children": children,
        "sex": sex,
        "smoker": smoker,
        "region": region
    }])

    row = normalize_inputs(row)
    pred = pipe.predict(row)[0]

    st.success(f"Estimated insurance charge: **${pred:,.2f}**")
    st.caption("Note: This is a statistical estimate from the trained model.")
