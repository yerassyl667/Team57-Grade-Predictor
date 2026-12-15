from pathlib import Path
import math

import joblib
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "model.joblib"
FEATURES = ["G1", "G2", "studytime", "absences", "failures", "grade_trend", "school", "sex", "address"]

st.set_page_config(page_title="GradePredict | Team 57", page_icon="🎓", layout="wide")

st.markdown("""
<style>
:root { --gp-accent:#818cf8; --gp-muted:color-mix(in srgb,var(--text-color,#e9edf7) 70%,transparent); --gp-border:color-mix(in srgb,var(--text-color,#e9edf7) 17%,transparent); --gp-panel:var(--secondary-background-color,#1b2539); }
[data-testid="stMainBlockContainer"], .block-container {max-width:1200px; padding-top:4.4rem; padding-bottom:1.6rem;}
[data-testid="stMainBlockContainer"] [data-testid="stVerticalBlock"] {gap:.72rem;}
[data-testid="stMainBlockContainer"] [data-testid="stHorizontalBlock"] {gap:1rem;}
.gp-brand {display:flex;align-items:center;gap:10px;}
.gp-mark {width:38px;height:38px;border-radius:11px;background:#4f46b4;color:#fff;display:grid;place-items:center;font-weight:800;font-size:19px;flex-shrink:0;}
.gp-name {font-size:19px;font-weight:800;letter-spacing:-.5px;line-height:1.2;}
.gp-sub {color:var(--gp-muted);font-size:11px;margin-top:2px;}
.gp-pill {margin-left:auto;border:1px solid var(--gp-border);border-radius:99px;padding:6px 11px;font-size:11px;font-weight:650;color:var(--gp-muted);white-space:nowrap;}
.gp-hero {padding:0 0 3px;}
.gp-hero h1 {font-size:clamp(1.75rem,3.2vw,2.45rem);letter-spacing:-.035em;line-height:1.2;margin:0;padding:0;font-weight:780;}
.gp-hero p {color:var(--gp-muted);font-size:14px;line-height:1.45;margin:5px 0 0;max-width:900px;}
.gp-section {font-weight:750;font-size:19px;letter-spacing:-.3px;margin:0;line-height:1.3;}
.gp-help {font-size:12px;color:var(--gp-muted);margin:3px 0 4px;line-height:1.5;}
.gp-kicker {font-size:11px;font-weight:700;color:var(--gp-muted);margin:2px 0 0;}
[data-testid="stForm"] {border:1px solid var(--gp-border);border-radius:15px;padding:16px;}
[data-testid="stVerticalBlockBorderWrapper"] {border-radius:15px;}
[data-testid="stFormSubmitButton"] button {border-radius:9px;font-weight:750;min-height:42px;background:#4f46b4;border:1px solid #4f46b4;color:white;}
[data-testid="stFormSubmitButton"] button:hover {background:#6057cf;border-color:#6057cf;color:white;}
[data-testid="stWidgetLabel"] {min-height:0;}
[data-testid="stWidgetLabel"] p {font-size:13px;line-height:1.3;}
.gp-result {text-align:center;padding:0;}
.gp-gauge {width:156px;max-width:100%;margin:0 auto;}
.gp-gauge svg {width:100%;display:block;overflow:visible;}
.gp-score {font-weight:800;font-size:36px;letter-spacing:-1.2px;fill:currentColor;}
.gp-unit {font-size:11px;letter-spacing:1px;font-weight:650;fill:currentColor;opacity:.75;}
.gp-result-label {font-size:13px;font-weight:700;margin-top:0;}
.gp-result-note {font-size:12px;color:var(--gp-muted);line-height:1.4;margin:3px auto 0;}
.gp-snapshot {display:grid;grid-template-columns:1fr 1fr;gap:8px;margin:0;}
.gp-mini {border:1px solid var(--gp-border);border-radius:10px;padding:8px 10px;text-align:left;}
.gp-mini span {font-size:11px;color:var(--gp-muted);display:block;}
.gp-mini strong {font-size:18px;display:block;margin-top:2px;}
.gp-metric {border:1px solid var(--gp-border);border-radius:12px;padding:11px 14px;min-height:92px;}
.gp-metric-label {font-size:12px;font-weight:700;color:var(--gp-muted);}
.gp-metric-value {font-size:28px;letter-spacing:-.7px;font-weight:800;line-height:1.2;margin-top:3px;}
.gp-metric-note {color:var(--gp-muted);font-size:11px;margin-top:3px;}
.gp-compare-row {display:grid;grid-template-columns:minmax(120px,1fr) minmax(60px,2fr) 44px;gap:10px;align-items:center;margin:5px 0;font-size:12px;}
.gp-bar-bg {height:8px;background:var(--gp-panel);border-radius:30px;overflow:hidden;}
.gp-bar {height:8px;border-radius:30px;}
.gp-footer {text-align:center;font-size:11px;color:var(--gp-muted);padding:3px 0;}
.gp-legal {font-size:11px;line-height:1.4;color:var(--gp-muted);margin:0;}
@media(max-width:640px){
 [data-testid="stMainBlockContainer"], .block-container {padding:4.2rem 1rem 1.2rem;}
 .gp-pill{display:none;}
 [data-testid="stForm"]{padding:12px;}
 [data-testid="stMainBlockContainer"] [data-testid="stHorizontalBlock"]{gap:.6rem;}
 .gp-compare-row{gap:7px;grid-template-columns:minmax(105px,1fr) minmax(45px,1fr) 38px;}
}
</style>
<div class="gp-brand"><div class="gp-mark">G³</div><div><div class="gp-name">GradePredict</div><div class="gp-sub">Introduction to Machine Learning · Team 57</div></div><div class="gp-pill">Linear Regression</div></div>
""", unsafe_allow_html=True)
st.markdown("""<div class="gp-hero"><h1>Student Grade Predictor</h1><p>Predict a student's final Portuguese course grade (G3, 0–20) from previous grades, study habits and student characteristics.</p></div>""", unsafe_allow_html=True)



@st.cache_resource
def load_model():
    pipeline = joblib.load(MODEL_PATH)
    if list(getattr(pipeline, "feature_names_in_", [])) != FEATURES:
        raise ValueError("The saved pipeline does not match the original nine features.")
    return pipeline


def make_input(g1, g2, studytime, absences, failures, school, sex, address):
    return pd.DataFrame([{
        "G1": g1, "G2": g2, "studytime": studytime, "absences": absences,
        "failures": failures, "grade_trend": g2 - g1, "school": school,
        "sex": sex, "address": address,
    }], columns=FEATURES)


def gauge_html(prediction=None):
    circumference = 2 * math.pi * 77
    # Only the visual arc is bounded; the numerical output is the raw model prediction.
    fraction = 0 if prediction is None else max(0.0, min(1.0, prediction / 20))
    score = "—" if prediction is None else f"{prediction:.2f}"
    arc = "" if prediction is None else f'<circle cx="100" cy="100" r="77" fill="none" stroke="#818cf8" stroke-width="10" stroke-linecap="round" stroke-dasharray="{fraction*circumference:.3f} {circumference:.3f}" transform="rotate(-90 100 100)"/>'
    return f'''<div class="gp-result"><div class="gp-gauge"><svg viewBox="0 0 200 200" role="img" aria-label="Predicted grade: {score} out of 20"><circle cx="100" cy="100" r="77" fill="none" stroke="currentColor" stroke-opacity=".12" stroke-width="10"/>{arc}<text x="100" y="99" text-anchor="middle" class="gp-score">{score}</text><text x="100" y="120" text-anchor="middle" class="gp-unit">OUT OF 20</text></svg></div><div class="gp-result-label">{'Ready to predict' if prediction is None else 'Final grade (G3)'}</div><div class="gp-result-note">{'Enter the student information and click Predict.' if prediction is None else ''}</div></div>'''


try:
    model = load_model()
except FileNotFoundError:
    st.error("model.joblib is missing. Place the original fitted pipeline next to app.py.")
    st.stop()
except Exception as exc:
    st.error(f"Could not load the saved model: {exc}")
    st.stop()

if "grade_result" not in st.session_state:
    st.session_state.grade_result = None

left, right = st.columns([1.45, 1], gap="medium")
with left:
    with st.form("prediction_form"):
        st.markdown('<div class="gp-section">Student Information</div>', unsafe_allow_html=True)
        a, b = st.columns(2)
        with a:
            g1 = st.slider("G1 — First-period grade", 0, 20, 12)
        with b:
            g2 = st.slider("G2 — Second-period grade", 0, 20, 13)
        a, b, c = st.columns([1.3, 1, 1])
        with a:
            studytime = st.selectbox("Weekly study time", [1, 2, 3, 4], index=1, format_func={1: "Less than 2 hours", 2: "2 to 5 hours", 3: "5 to 10 hours", 4: "More than 10 hours"}.get)
        with b:
            absences = st.number_input("School absences", min_value=0, max_value=32, value=2, step=1)
        with c:
            failures = st.selectbox("Past class failures", [0, 1, 2, 3], index=0)
        a, b, c = st.columns([1.3, 1, 1])
        with a:
            school = st.selectbox("School", ["GP", "MS"], format_func={"GP": "GP", "MS": "MS"}.get, help="GP — Gabriel Pereira; MS — Mousinho da Silveira")
        with b:
            sex = st.selectbox("Sex", ["F", "M"], format_func={"F": "Female", "M": "Male"}.get)
        with c:
            address = st.selectbox("Home address", ["U", "R"], format_func={"U": "Urban", "R": "Rural"}.get)
        submitted = st.form_submit_button("Predict", type="primary", use_container_width=True)

    if submitted:
        try:
            X = make_input(g1, g2, studytime, absences, failures, school, sex, address)
            prediction = float(model.predict(X)[0])
            if not math.isfinite(prediction):
                raise ValueError("Non-finite prediction")
            st.session_state.grade_result = {"prediction": prediction, "g1": g1, "g2": g2, "trend": g2 - g1}
        except Exception as exc:
            st.session_state.grade_result = None
            st.error(f"Prediction failed: {exc}")

with right:
    with st.container(border=True):
        st.markdown('<div class="gp-section">Predicted Final Grade</div>', unsafe_allow_html=True)
        result = st.session_state.grade_result
        st.markdown(gauge_html(None if result is None else result["prediction"]), unsafe_allow_html=True)
        previous_grade = "—" if result is None else f'{result["g2"]} / 20'
        trend = "—" if result is None else f'{result["trend"]:+d}'
        st.markdown(f'<div class="gp-snapshot"><div class="gp-mini"><span>Previous grade (G2)</span><strong>{previous_grade}</strong></div><div class="gp-mini"><span>Grade trend (G2 − G1)</span><strong>{trend}</strong></div></div>', unsafe_allow_html=True)
        if result is not None and not 0 <= result["prediction"] <= 20:
            st.warning("The raw prediction is outside the valid grade range. Linear Regression is not bounded.")
        st.markdown('<p class="gp-legal">Educational estimate, not an official grade. The result reflects the last submitted profile.</p>', unsafe_allow_html=True)

st.markdown('<div class="gp-section">Model Performance</div><div class="gp-help">Linear Regression · UCI Student Performance · 649 records · 130 held-out test records</div>', unsafe_allow_html=True)
for col, (label, value, note) in zip(st.columns(3), [("RMSE", "1.16", "Root mean squared error · grade points"), ("MAE", "0.75", "Mean absolute error · grade points"), ("R²", "0.86", "Coefficient of determination")]):
    with col:
        st.markdown(f'<div class="gp-metric"><div class="gp-metric-label">{label}</div><div class="gp-metric-value">{value}</div><div class="gp-metric-note">{note}</div></div>', unsafe_allow_html=True)

with st.container(border=True):
    st.markdown('<div class="gp-section">Model comparison</div><div class="gp-help">Test RMSE in grade points · lower is better</div>', unsafe_allow_html=True)
    for name, rmse, color in [("Linear Regression", 1.16, "#818cf8"), ("KNN (k=7)", 1.41, "#77859c"), ("Decision Tree (depth=3)", 1.39, "#77859c")]:
        st.markdown(f'<div class="gp-compare-row"><span>{name}</span><div class="gp-bar-bg"><div class="gp-bar" style="width:{rmse/1.6*100:.2f}%;background:{color}"></div></div><strong>{rmse:.2f}</strong></div>', unsafe_allow_html=True)
    st.caption("Linear Regression was selected because it achieved the lowest test RMSE and lowest mean 5-fold CV RMSE among the three models.")

with st.expander("About the model, preprocessing and limitations"):
    st.write("Numerical features: median imputation and StandardScaler. Categorical features: most-frequent imputation and OneHotEncoder. Grade trend is calculated as G2 − G1. The fitted pipeline is loaded from model.joblib and used only for prediction.")
    st.write("Earlier grades are strongly predictive, but the model may miss sudden declines or recoveries. It was evaluated on historical data from two Portuguese schools; results may not generalize to other schools. Predictions must not be used as the sole basis for educational decisions.")
    st.markdown("Dataset: [UCI Student Performance](https://archive.ics.uci.edu/dataset/320/student+performance) (Portuguese course, 649 records).")

st.markdown('<div class="gp-footer">GradePredict · Team 57</div>', unsafe_allow_html=True)
