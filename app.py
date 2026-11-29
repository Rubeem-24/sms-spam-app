import streamlit as st
import joblib
from pathlib import Path

st.set_page_config(page_title="SMS Spam Detector")

@st.cache_resource
def load_model():
    model_path = Path(__file__).parent / "model.pkl"
    return joblib.load(model_path)

model = load_model()