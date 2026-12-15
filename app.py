from pathlib import Path
import math

import joblib
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "model.joblib"
FEATURES = ["G1", "G2", "studytime", "absences", "failures", "grade_trend", "school", "sex", "address"]

st.set_page_config(page_title="Student Grade Predictor | Team 57", page_icon="🎓", layout="centered")

@st.cache_resource
def load_model():
    pipeline = joblib.load(MODEL_PATH)
    if list(getattr(pipeline, "feature_names_in_", [])) != FEATURES:
        raise ValueError("The saved pipeline does not match the original nine features.")
    return pipeline


def make_input(g1, g2, studytime, absences, failures, school, sex, address):
    return pd.DataFrame([{
        "G1": g1,
        "G2": g2,
        "studytime": studytime,
        "absences": absences,
        "failures": failures,
        "grade_trend": g2 - g1,
        "school": school,
        "sex": sex,
        "address": address,
    }], columns=FEATURES)


st.caption("INTRODUCTION TO MACHINE LEARNING  /  TEAM 57")
st.title("Student Grade Predictor")
st.write("Predict a student's final Portuguese course grade (G3, on a 0–20 scale) from previous grades, study habits and student characteristics.")
st.caption("Educational demonstration • UCI Student Performance dataset • Linear Regression")

try:
    model = load_model()
except FileNotFoundError:
    st.error("model.joblib is missing. Export the fitted Linear Regression pipeline from the original notebook or run export_model.py once, then restart the app.")
    st.stop()
except Exception as exc:
    st.error(f"Could not load the saved model: {exc}")
    st.stop()

with st.form("prediction_form"):
    st.subheader("Academic information")
    a, b = st.columns(2)
    with a:
        g1 = st.slider("G1 — First-period grade", 0, 20, 12)
    with b:
        g2 = st.slider("G2 — Second-period grade", 0, 20, 13)
    studytime = st.selectbox("Weekly study time", [1, 2, 3, 4], index=1, format_func={1: "1 — Less than 2 hours", 2: "2 — 2 to 5 hours", 3: "3 — 5 to 10 hours", 4: "4 — More than 10 hours"}.get)
    a, b = st.columns(2)
    with a:
        absences = st.number_input("School absences", min_value=0, max_value=32, value=2, step=1)
    with b:
        failures = st.selectbox("Past class failures", [0, 1, 2, 3], index=0)
    st.subheader("Student characteristics")
    school = st.selectbox("School", ["GP", "MS"], format_func={"GP": "GP — Gabriel Pereira", "MS": "MS — Mousinho da Silveira"}.get)
    a, b = st.columns(2)
    with a:
        sex = st.selectbox("Sex (dataset category)", ["F", "M"], format_func={"F": "F — Female", "M": "M — Male"}.get)
    with b:
        address = st.selectbox("Home address type", ["U", "R"], format_func={"U": "U — Urban", "R": "R — Rural"}.get)
    submitted = st.form_submit_button("Predict", type="primary", use_container_width=True)

if submitted:
    X = make_input(g1, g2, studytime, absences, failures, school, sex, address)
    try:
        prediction = float(model.predict(X)[0])
        if not math.isfinite(prediction):
            raise ValueError("Non-finite prediction")
    except Exception as exc:
        st.error(f"Prediction failed: {exc}")
    else:
        st.success(f"Predicted final grade (G3): {prediction:.2f} / 20")
        st.caption(f"Calculated grade trend: G2 − G1 = {g2 - g1:+d}. This value is included automatically.")
        if prediction < 0 or prediction > 20:
            st.warning("The raw Linear Regression prediction is outside the valid grade range. The model is not bounded; use caution with extreme inputs.")
        st.caption("This is a statistical estimate, not an official grade or a decision about a student.")

st.divider()
st.subheader("Model performance")
st.caption("Held-out test set: 130 students. Metrics reported in Team 57's final Week 4 slides.")
a, b, c = st.columns(3)
a.metric("RMSE", "1.16")
b.metric("MAE", "0.75")
c.metric("R²", "0.86")
with st.expander("About the model and its limitations"):
    st.write("Linear Regression was selected because it had the lowest test RMSE and the lowest mean 5-fold CV RMSE among the three project models.")
    st.table(pd.DataFrame({"Model": ["Linear Regression", "KNN (k=7)", "Decision Tree (depth=3)"], "Test RMSE": [1.16, 1.41, 1.39], "Test MAE": [0.75, 0.97, 0.79], "R²": [0.86, 0.80, 0.80]}))
    st.write("The saved pipeline applies median imputation and StandardScaler to numerical features, and most-frequent imputation and OneHotEncoder to categorical features. It does not train in the app.")
    st.write("Earlier grades are strongly predictive, but the model may miss sudden declines or recoveries. It was evaluated on historical data from two Portuguese schools; results may not generalize to other schools. Predictions must not be used as the sole basis for educational decisions.")
    st.markdown("Dataset: [UCI Student Performance](https://archive.ics.uci.edu/dataset/320/student+performance) (Portuguese course, 649 records).")
