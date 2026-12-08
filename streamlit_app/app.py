import json
import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Customer Churn Predictor", page_icon="📊", layout="centered")

st.markdown("""
<style>
.hero {
    background: linear-gradient(135deg, #6a11cb 0%, #2575fc 100%);
    padding: 28px; border-radius: 18px; color: white; text-align: center;
    margin-bottom: 24px; box-shadow: 0 8px 24px rgba(37,117,252,.35);
}
.hero h1 { margin: 0; font-size: 2.2rem; }
.hero p { margin: 6px 0 0; opacity: .9; }
.card { padding: 22px; border-radius: 16px; text-align: center; margin-top: 18px;
        animation: pop .6s ease; }
.stay { background: #e8f9ee; border: 2px solid #2ecc71; color: #1e8449; }
.leave { background: #fdecea; border: 2px solid #e74c3c; color: #b03a2e; }
.card h2 { margin: 0 0 6px; font-size: 1.8rem; }
@keyframes pop { 0% {transform: scale(.7); opacity: 0;} 100% {transform: scale(1); opacity: 1;} }
div.stButton > button {
    width: 100%; border-radius: 12px; padding: 12px; font-size: 1.1rem; font-weight: 600;
    background: linear-gradient(135deg, #6a11cb, #2575fc); color: white; border: none;
}
div.stButton > button:hover { transform: translateY(-2px); transition: .2s; color: white; }
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def load():
    model = joblib.load("model.joblib")
    with open("meta.json") as f:
        meta = json.load(f)
    return model, meta


model, meta = load()

st.markdown(
    f"""<div class="hero"><h1>📊 Customer Churn Predictor</h1>
    <p>🤖 Logistic Regression &nbsp;|&nbsp; 🎯 Test accuracy: {meta['accuracy']:.1%}</p></div>""",
    unsafe_allow_html=True,
)

st.subheader("📝 Customer details")
row = {}
col1, col2 = st.columns(2)
for i, (name, info) in enumerate(meta["num"].items()):
    target = col1 if i % 2 == 0 else col2
    if info["is_int"]:
        row[name] = target.number_input(
            f"🔢 {name}", min_value=int(info["min"]), max_value=int(info["max"]),
            value=int(info["median"]), step=1)
    else:
        row[name] = target.number_input(
            f"💲 {name}", min_value=info["min"], max_value=info["max"],
            value=info["median"])
for i, (name, options) in enumerate(meta["cat"].items()):
    target = col1 if i % 2 == 0 else col2
    row[name] = target.selectbox(f"📌 {name}", options)

if st.button("🔮 Predict"):
    with st.spinner("Analyzing customer... 🧠"):
        proba = float(model.predict_proba(pd.DataFrame([row]))[0, 1])

    if proba >= 0.5:
        st.markdown(
            f"""<div class="card leave"><h2>😢 Customer is likely to LEAVE</h2>
            <p>Churn probability: <b>{proba:.1%}</b></p></div>""",
            unsafe_allow_html=True)
        st.snow()
    else:
        st.markdown(
            f"""<div class="card stay"><h2>😍 Customer is likely to STAY</h2>
            <p>Churn probability: <b>{proba:.1%}</b></p></div>""",
            unsafe_allow_html=True)
        st.balloons()

    m1, m2 = st.columns(2)
    m1.metric("⚠️ Churn risk", f"{proba:.1%}")
    m2.metric("💚 Retention chance", f"{1 - proba:.1%}")
    st.progress(proba)
