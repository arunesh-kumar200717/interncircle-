from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

MODEL_PATH = Path(__file__).parent / "model.joblib"
st.set_page_config(page_title="Titanic Survival Predictor", page_icon="🚢")


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


st.title("🚢 Titanic Survival Predictor")
st.write("Move the inputs to see the estimate update.")

try:
    bundle = load_model()
except FileNotFoundError:
    st.error("Model file missing. Run train_model.py and add model.joblib.")
    st.stop()
except Exception:
    st.error("The model could not be loaded. Check the package versions in requirements.txt.")
    st.stop()

pclass = st.selectbox("Ticket class", [1, 2, 3], index=2)
sex = st.radio("Sex", ["female", "male"], horizontal=True)
age = st.slider("Age", 1, 80, 30)
fare = st.slider("Fare paid (£)", 0, 512, 15)
if fare == 0:
    st.warning("A zero fare is very rare in this data, so treat the estimate with caution.")

values = {"pclass": pclass, "sex": int(sex == "female"), "age": age, "fare": fare}
row = pd.DataFrame([values])[bundle["features"]]
chance = bundle["model"].predict_proba(row)[0][1]

st.metric("Estimated chance of survival", f"{chance:.0%}")
st.progress(float(chance))
st.caption(
    f"Decision tree trained on the public Titanic passenger data "
    f"(test accuracy {bundle['accuracy']:.1%}). Educational example only. No input is saved by this app."
)
