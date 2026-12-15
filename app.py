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
:root { --gp-accent: #818cf8; --gp-muted: color-mix(in srgb, var(--text-color, #e9edf7) 66%, transparent); --gp-border: color-mix(in srgb, var(--text-color, #e9edf7) 15%, transparent); --gp-panel: var(--secondary-background-color, #1b2539); }
.block-container {max-width: 1180px; padding-top: 2.6rem; padding-bottom: 2rem;}
.gp-brand {display:flex; align-items:center; gap:12px; margin-bottom:28px;}
.gp-mark {width:42px;height:42px;border-radius:13px;background:#4f46b4;color:#fff;display:grid;place-items:center;font-weight:800;font-size:20px;flex-shrink:0;}
.gp-name {font-size:20px;font-weight:800;letter-spacing:-.6px;line-height:1.15;}
.gp-sub {color:var(--gp-muted);font-size:11px;letter-spacing:1.1px;text-transform:uppercase;margin-top:4px;}
.gp-pill {margin-left:auto;border:1px solid var(--gp-border);border-radius:99px;padding:7px 12px;font-size:11px;font-weight:650;color:var(--gp-muted);white-space:nowrap;}
.gp-hero {padding:0 0 23px;}
.gp-eyebrow {color:var(--gp-accent);font-size:11px;font-weight:750;letter-spacing:2px;text-transform:uppercase;margin-bottom:9px;}
.gp-hero h1 {font-size:clamp(2rem, 4.4vw, 3.2rem);letter-spacing:-.045em;line-height:1.12;margin:0;padding:0;font-weight:800;}
.gp-hero p {color:var(--gp-muted);font-size:15px;line-height:1.65;max-width:740px;margin:10px 0 0;}
.gp-section {font-weight:750;font-size:19px;letter-spacing:-.35px;margin:0;}
.gp-help {font-size:13px;color:var(--gp-muted);margin:5px 0 14px;line-height:1.5;}
.gp-kicker {font-size:10px;font-weight:750;letter-spacing:1.5px;text-transform:uppercase;color:var(--gp-muted);margin:6px 0 8px;}
[data-testid="stForm"] {border:1px solid var(--gp-border);border-radius:20px;padding:22px;}
[data-testid="stVerticalBlockBorderWrapper"] {border-radius:20px;}
[data-testid="stFormSubmitButton"] button {border-radius:10px;font-weight:750;min-height:46px;background:#4f46b4;border:1px solid #4f46b4;color:white;}
[data-testid="stFormSubmitButton"] button:hover {background:#6057cf;border-color:#6057cf;color:white;}
.gp-result {text-align:center;padding:10px 0 12px;}
.gp-gauge {width:220px;max-width:100%;margin:4px auto;}
.gp-gauge svg {width:100%;display:block;overflow:visible;}
.gp-score {font-weight:800;font-size:34px;letter-spacing:-1.2px;fill:currentColor;}
.gp-unit {font-size:10px;letter-spacing:2px;font-weight:700;fill:currentColor;opacity:.62;}
.gp-result-label {font-size:14px;font-weight:700;margin-top:4px;}
.gp-result-note {font-size:12px;color:var(--gp-muted);line-height:1.6;max-width:310px;margin:5px auto 0;}
.gp-snapshot {display:grid;grid-template-columns:1fr 1fr;gap:9px;margin:14px 0 8px;}
.gp-mini {border:1px solid var(--gp-border);border-radius:12px;padding:11px 13px;text-align:left;}
.gp-mini span {font-size:11px;color:var(--gp-muted);display:block;}
.gp-mini strong {font-size:19px;display:block;margin-top:3px;}
.gp-metric {border:1px solid var(--gp-border);border-radius:15px;padding:15px 17px;min-height:110px;}
.gp-metric-label {font-size:11px;font-weight:700;letter-spacing:1px;color:var(--gp-muted);}
.gp-metric-value {font-size:31px;letter-spacing:-1px;font-weight:800;margin-top:4px;}
.gp-metric-note {color:var(--gp-muted);font-size:11px;margin-top:4px;}
.gp-compare-row {display:grid;grid-template-columns:minmax(120px,1fr) minmax(60px,2fr) 44px;gap:12px;align-items:center;margin:12px 0;font-size:12px;}
.gp-bar-bg {height:9px;background:var(--gp-panel);border-radius:30px;overflow:hidden;}
.gp-bar {height:9px;border-radius:30px;}
.gp-footer {text-align:center;font-size:11px;color:var(--gp-muted);letter-spacing:.3px;padding:12px 0 0;}
@media(max-width:640px){.block-container{padding:1.5rem 1rem;} .gp-brand{margin-bottom:20px;} .gp-pill{display:none;} [data-testid="stForm"]{padding:14px;} .gp-compare-row{gap:8px;grid-template-columns:minmax(100px,1fr) minmax(45px,1fr) 38px;} }
</style>
<div class="gp-brand"><div class="gp-mark">G³</div><div><div class="gp-name">GradePredict</div><div class="gp-sub">Introduction to Machine Learning · Team 57</div></div><div class="gp-pill">LINEAR REGRESSION</div></div>
<div class="gp-hero"><div class="gp-eyebrow">Student performance analytics</div><h1>Predict your final grade.</h1><p>Estimate a student's final Portuguese course grade (G3, on a 0–20 scale) using previous grades, study habits and student characteristics.</p></div>
""", unsafe_allow_html=True)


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
    return f'''<div class="gp-result"><div class="gp-gauge"><svg viewBox="0 0 200 200" role="img" aria-label="Predicted grade: {score} out of 20"><circle cx="100" cy="100" r="77" fill="none" stroke="currentColor" stroke-opacity=".12" stroke-width="10"/>{arc}<text x="100" y="99" text-anchor="middle" class="gp-score">{score}</text><text x="100" y="120" text-anchor="middle" class="gp-unit">OUT OF 20</text></svg></div><div class="gp-result-label">{'Ready to predict' if prediction is None else 'Predicted final grade (G3)'}</div><div class="gp-result-note">{'Complete the student profile and select Predict.' if prediction is None else 'Statistical estimate from the saved Linear Regression pipeline.'}</div></div>'''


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

left, right = st.columns([1.35, 1], gap="large")
with left:
    with st.form("prediction_form"):
        st.markdown('<div class="gp-section">01 / Student profile</div><div class="gp-help">Enter the academic information and student characteristics.</div><div class="gp-kicker">Academic information</div>', unsafe_allow_html=True)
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
        st.markdown('<div class="gp-kicker">Student characteristics</div>', unsafe_allow_html=True)
        school = st.selectbox("School", ["GP", "MS"], format_func={"GP": "GP — Gabriel Pereira", "MS": "MS — Mousinho da Silveira"}.get)
        a, b = st.columns(2)
        with a:
            sex = st.selectbox("Sex (dataset category)", ["F", "M"], format_func={"F": "F — Female", "M": "M — Male"}.get)
        with b:
            address = st.selectbox("Home address type", ["U", "R"], format_func={"U": "U — Urban", "R": "R — Rural"}.get)
        submitted = st.form_submit_button("Predict final grade", type="primary", use_container_width=True)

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
        st.markdown('<div class="gp-section">02 / Prediction result</div><div class="gp-help">Output of the trained regression model</div>', unsafe_allow_html=True)
        result = st.session_state.grade_result
        st.markdown(gauge_html(None if result is None else result["prediction"]), unsafe_allow_html=True)
        if result is not None:
            st.markdown(f'<div class="gp-snapshot"><div class="gp-mini"><span>Previous grade (G2)</span><strong>{result["g2"]} / 20</strong></div><div class="gp-mini"><span>Grade trend (G2 − G1)</span><strong>{result["trend"]:+d}</strong></div></div>', unsafe_allow_html=True)
            if not 0 <= result["prediction"] <= 20:
                st.warning("The raw prediction is outside the valid grade range. The model is not bounded; use caution with extreme inputs.")
            st.caption("Result reflects the most recently submitted profile. Grade trend is calculated automatically.")
        st.caption("Educational demonstration only — not an official grade or a decision about a student.")
    with st.container(border=True):
        st.markdown('<div class="gp-kicker">Model details</div><div class="gp-section">Linear Regression</div><div class="gp-help">UCI Student Performance · Portuguese course</div>', unsafe_allow_html=True)
        a, b = st.columns(2)
        with a:
            st.metric("Dataset records", "649")
        with b:
            st.metric("Test records", "130")
        st.caption("Saved preprocessing + regression pipeline. No retraining during prediction.")

st.divider()
st.markdown('<div class="gp-section">03 / Model performance</div><div class="gp-help">Held-out test set · Team 57 final project results</div>', unsafe_allow_html=True)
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

st.markdown('<div class="gp-footer">GRADEPREDICT · TEAM 57 · INTRODUCTION TO MACHINE LEARNING</div>', unsafe_allow_html=True)
