import streamlit as st
import joblib
from pathlib import Path
import sklearn

st.set_page_config(page_title="SMS Spam Detector")
st.title("SMS Spam Detector")
st.write("Type a message and the model will tell you if it is spam or ham.")

@st.cache_resource
def load_model():
    model_path = Path(__file__).parent / "model.pkl"
    return joblib.load(model_path)

try:
    model = load_model()
except Exception as e:
    st.error(f"Could not load the model: {e}")
    st.write("scikit-learn on server:", sklearn.__version__)
    st.write("Files next to app.py:", [p.name for p in Path(__file__).parent.iterdir()])
    st.stop()

text = st.text_area("Enter message here")

if st.button("Predict"):
    if text.strip() == "":
        st.warning("Please enter a message first.")
    else:
        st.success(f"Prediction: {model.predict([text])[0]}")