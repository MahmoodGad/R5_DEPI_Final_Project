from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Churn risk", layout="wide", initial_sidebar_state="collapsed")

HIGH = 0.5   # same cutoff the model uses to call a churner
SOME = 0.25  # below this we call it low risk

st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=Bricolage+Grotesque:opsz,wght@12..96,500;12..96,700&family=Public+Sans:wght@400;500;600&display=swap');

#MainMenu, footer, header[data-testid="stHeader"] { visibility: hidden; height: 0; }
.stApp { background: #E9EDF0; font-family: 'Public Sans', sans-serif; color: #14202B; }
.block-container { max-width: 1180px; padding-top: 2.4rem; padding-bottom: 4rem; }

.page-title { font-family: 'Bricolage Grotesque', sans-serif; font-weight: 700;
    font-size: 2.4rem; letter-spacing: -0.02em; line-height: 1.05; margin: 0 0 .5rem; color: #0E2A35; }
.page-sub { font-size: 1rem; color: #4A5B68; max-width: 56ch; margin: 0 0 1.4rem; line-height: 1.5; }

/* tabs */
button[data-baseweb="tab"] p { font-family: 'Bricolage Grotesque', sans-serif; font-size: 1.05rem; font-weight: 700; }
button[data-baseweb="tab"][aria-selected="true"] p { color: #0F6B7E; }
[data-baseweb="tab-highlight"] { background-color: #0F6B7E !important; }
[data-baseweb="tab-list"] { gap: 1.6rem; margin-bottom: 1.2rem; }

/* form cards */
[data-testid="stVerticalBlockBorderWrapper"] {
    background: #fff; border: 1px solid #D3DBE1; border-radius: 8px; padding: .3rem .4rem .5rem; }
.sec { font-family: 'Bricolage Grotesque', sans-serif; font-weight: 700; font-size: 1.12rem;
    color: #0E2A35; margin: 0 0 .9rem; }
.sec-note { font-size: .84rem; color: #5E6F7B; margin: .2rem 0 .8rem; line-height: 1.5; }
.field { font-size: .9rem; font-weight: 500; color: #243642; margin: 0 0 .35rem; min-height: 1.3rem; }

label p, [data-testid="stWidgetLabel"] p { font-size: .9rem !important; font-weight: 500; color: #243642; }
[data-baseweb="select"] > div, .stNumberInput input { background: #fff; border-color: #B4C0C9; }
[data-testid="stExpander"] details { background: #F6F8F9; border-color: #D3DBE1; border-radius: 6px; }
[data-testid="stFileUploaderDropzone"] { background: #fff; border: 1px dashed #8FA2AF; border-radius: 8px; }
[data-testid="stMetric"] { background: #fff; border: 1px solid #D3DBE1; border-radius: 8px; padding: 14px 18px; }

/* buttons double as on/off chips: filled = selected / yes, outline = no */
button[kind="primary"], button[data-testid="stBaseButton-primary"] {
    background: #0F6B7E; border: 1px solid #0F6B7E; color: #fff;
    border-radius: 6px; font-weight: 600; min-height: 2.5rem; }
button[kind="primary"]:hover, button[data-testid="stBaseButton-primary"]:hover {
    background: #0B5666; border-color: #0B5666; color: #fff; }
button[kind="secondary"], button[data-testid="stBaseButton-secondary"] {
    background: #fff; border: 1px solid #B4C0C9; color: #3B4D59;
    border-radius: 6px; font-weight: 500; min-height: 2.5rem; }
button[kind="secondary"]:hover, button[data-testid="stBaseButton-secondary"]:hover {
    background: #F2F7F8; border-color: #0F6B7E; color: #0F6B7E; }
button[kind="primary"] p, button[data-testid="stBaseButton-primary"] p,
button[kind="secondary"] p, button[data-testid="stBaseButton-secondary"] p {
    color: inherit; font-size: .9rem; }
button:disabled { opacity: .5; cursor: not-allowed; }

[data-testid="stHorizontalBlock"] { align-items: flex-start; }
/* only the column that holds the result panel sticks */
[data-testid="stColumn"]:has(.result) { position: sticky; top: 1.6rem; }

.result { background: #0E2A35; color: #F2F6F8; border-radius: 8px; padding: 30px 30px 26px; }
.result .verdict { font-family: 'Bricolage Grotesque', sans-serif; font-weight: 700;
    font-size: 2rem; letter-spacing: -0.015em; line-height: 1.1; margin: 0 0 .35rem; }
.result .read { font-size: .95rem; color: #AFC2CC; margin: 0 0 1rem; line-height: 1.45; }
.gauge { display: block; width: 100%; max-width: 330px; margin: 0 auto; }
.gauge .arc { animation: sweep .9s cubic-bezier(.2,.7,.2,1); }
@keyframes sweep { from { stroke-dasharray: 0 283; } }
@media (prefers-reduced-motion: reduce) { .gauge .arc { animation: none; } }
.gauge-note { text-align: center; font-size: .78rem; color: #84A0AE; margin: .2rem 0 0; }

.levers { margin-top: 1.6rem; padding-top: 1.1rem; border-top: 1px solid rgba(255,255,255,.14); }
.levers h4 { font-family: 'Bricolage Grotesque', sans-serif; font-size: 1.05rem; margin: 0 0 .6rem; color: #F2F6F8; }
.lever { display: flex; justify-content: space-between; gap: 12px; padding: 9px 0;
    border-bottom: 1px solid rgba(255,255,255,.08); font-size: .93rem; }
.lever:last-of-type { border-bottom: none; }
.lever .to { white-space: nowrap; font-weight: 600; }
.lever .to span { color: #6FD3A6; font-weight: 500; margin-left: 8px; }
.levers .fine { font-size: .78rem; color: #84A0AE; margin: .7rem 0 0; line-height: 1.4; }
</style>
""",
    unsafe_allow_html=True,
)


@st.cache_resource
def load_model():
    return joblib.load(Path(__file__).parent / "churn_model.joblib")


model = load_model()

# what the model was trained on. the csv upload gets checked against this
YES_NO = ["No", "Yes"]
CATEGORIES = {
    "gender": ["Female", "Male"],
    "Partner": YES_NO,
    "Dependents": YES_NO,
    "PhoneService": YES_NO,
    "MultipleLines": YES_NO,
    "InternetService": ["DSL", "Fiber optic", "No"],
    "OnlineSecurity": YES_NO,
    "OnlineBackup": YES_NO,
    "DeviceProtection": YES_NO,
    "TechSupport": YES_NO,
    "StreamingTV": YES_NO,
    "StreamingMovies": YES_NO,
    "Contract": ["Month-to-month", "One year", "Two year"],
    "PaperlessBilling": YES_NO,
    "PaymentMethod": [
        "Bank transfer (automatic)",
        "Credit card (automatic)",
        "Electronic check",
        "Mailed check",
    ],
}
NUMERIC = ["SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges"]


# ------------------------------------------------------------------ controls
# streamlit's own toggles and radios are nearly invisible on a light page,
# so these are plain buttons: filled teal means on / selected
def switch(label, key, default=False, locked=None):
    """Yes/No chip. `locked` pins it to True/False and disables the button."""
    if key not in st.session_state:
        st.session_state[key] = default
    on = st.session_state[key] if locked is None else locked
    text = f"{label}  ·  {'Yes' if on else 'No'}"
    if st.button(
        text,
        key=f"btn_{key}",
        type="primary" if on else "secondary",
        disabled=locked is not None,
        use_container_width=True,
    ):
        st.session_state[key] = not on
        st.rerun()
    return "Yes" if on else "No"


def choice(label, options, key, default=None):
    """One-of-n selector shown as a row of buttons."""
    if key not in st.session_state:
        st.session_state[key] = default or options[0]
    st.markdown(f'<div class="field">{label}</div>', unsafe_allow_html=True)
    for col, opt in zip(st.columns(len(options), gap="small"), options):
        picked = st.session_state[key] == opt
        if col.button(opt, key=f"btn_{key}_{opt}", type="primary" if picked else "secondary", use_container_width=True):
            st.session_state[key] = opt
            st.rerun()
    return st.session_state[key]


def spacer():
    st.markdown('<div class="field">&nbsp;</div>', unsafe_allow_html=True)


# ------------------------------------------------------------------ single customer
def single_page():
    left, right = st.columns([3, 2], gap="large")

    with left:
        with st.container(border=True):
            st.markdown('<div class="sec">Account</div>', unsafe_allow_html=True)
            a1, a2 = st.columns(2)
            tenure = a1.slider("Months as a customer", 1, 72, 29)
            monthly = a2.slider("Monthly charge ($)", 18.25, 118.75, 70.35, step=0.05)
            contract = choice("Contract", CATEGORIES["Contract"], "contract", "Month-to-month")
            st.write("")
            b1, b2 = st.columns(2)
            payment = b1.selectbox(
                "Payment method",
                ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"],
            )
            with b2:
                spacer()
                paperless = switch("Paperless billing", "paperless", True)

            auto_total = float(min(max(round(tenure * monthly, 2), 18.8), 8684.8))
            with st.expander("Total charges"):
                st.caption(f"Estimated from tenure × monthly charge: ${auto_total:,.2f}")
                manual = st.checkbox("Enter total charges manually")
                total = (
                    st.number_input("Total charges ($)", 18.8, 8684.8, auto_total, step=10.0)
                    if manual
                    else auto_total
                )

        with st.container(border=True):
            st.markdown('<div class="sec">Services</div>', unsafe_allow_html=True)
            internet = choice("Internet", CATEGORIES["InternetService"], "internet", "Fiber optic")
            no_net = internet == "No"
            st.markdown(
                '<div class="sec-note">A customer needs phone or internet, so choosing no internet keeps '
                "phone on. Add-ons need an internet connection.</div>",
                unsafe_allow_html=True,
            )
            s1, s2 = st.columns(2)
            with s1:
                phone = switch("Phone service", "phone", True, locked=True if no_net else None)
            with s2:
                lines = switch("Multiple lines", "lines", locked=False if phone == "No" else None)
            c1, c2, c3 = st.columns(3)
            lock = False if no_net else None
            with c1:
                security = switch("Online security", "security", locked=lock)
                backup = switch("Online backup", "backup", locked=lock)
            with c2:
                protection = switch("Device protection", "protection", locked=lock)
                tech = switch("Tech support", "tech", locked=lock)
            with c3:
                tv = switch("Streaming TV", "tv", locked=lock)
                movies = switch("Streaming movies", "movies", locked=lock)

        with st.container(border=True):
            st.markdown('<div class="sec">Customer</div>', unsafe_allow_html=True)
            gender = choice("Gender", CATEGORIES["gender"], "gender", "Female")
            st.write("")
            k1, k2, k3 = st.columns(3)
            with k1:
                senior = switch("Senior citizen", "senior")
            with k2:
                partner = switch("Has a partner", "partner")
            with k3:
                dependents = switch("Has dependents", "dependents")

    row = {
        "SeniorCitizen": 1 if senior == "Yes" else 0,
        "tenure": int(tenure),
        "MonthlyCharges": float(monthly),
        "TotalCharges": float(total),
        "gender": gender,
        "Partner": partner,
        "Dependents": dependents,
        "PhoneService": phone,
        "MultipleLines": lines,
        "InternetService": internet,
        "OnlineSecurity": security,
        "OnlineBackup": backup,
        "DeviceProtection": protection,
        "TechSupport": tech,
        "StreamingTV": tv,
        "StreamingMovies": movies,
        "Contract": contract,
        "PaperlessBilling": paperless,
        "PaymentMethod": payment,
    }

    # try changing one thing at a time and see what the model says
    scenarios = []
    for c in ["One year", "Two year"]:
        if c != contract:
            scenarios.append((f"Move to a {c.lower()} contract", {"Contract": c}))
    if payment in ("Electronic check", "Mailed check"):
        for m in ["Bank transfer (automatic)", "Credit card (automatic)"]:
            scenarios.append((f"Pay by {m.split(' (')[0].lower()}, automatic", {"PaymentMethod": m}))
    if not no_net:
        if security == "No":
            scenarios.append(("Add online security", {"OnlineSecurity": "Yes"}))
        if tech == "No":
            scenarios.append(("Add tech support", {"TechSupport": "Yes"}))

    frame = pd.DataFrame([row] + [{**row, **chg} for _, chg in scenarios])
    probs = model.predict_proba(frame)[:, 1]
    p = float(probs[0])

    levers = sorted(
        [
            (text, float(alt), p - float(alt))
            for (text, _), alt in zip(scenarios, probs[1:])
            if p - float(alt) >= 0.01
        ],
        key=lambda x: -x[2],
    )[:3]

    if p >= HIGH:
        verdict, color = "Likely to leave", "#FF7A59"
        read = "The model expects this customer to churn. Worth a retention conversation soon."
    elif p >= SOME:
        verdict, color = "Some risk", "#F2B84B"
        read = "Not past the decision line, but the risk is meaningful. Keep an eye on this account."
    else:
        verdict, color = "Likely to stay", "#5FD0A0"
        read = "The model sees low churn risk for this customer profile."

    arc_len = 283  # half the circumference for r=90
    gauge = (
        '<svg class="gauge" viewBox="0 0 220 128" xmlns="http://www.w3.org/2000/svg" role="img" '
        f'aria-label="Churn probability {p:.0%}">'
        '<path d="M 20 110 A 90 90 0 0 1 200 110" fill="none" stroke="rgba(255,255,255,.12)" '
        'stroke-width="14" stroke-linecap="round"/>'
        f'<path class="arc" d="M 20 110 A 90 90 0 0 1 200 110" fill="none" stroke="{color}" '
        f'stroke-width="14" stroke-linecap="round" stroke-dasharray="{p * arc_len:.1f} {arc_len}"/>'
        '<line x1="110" y1="6" x2="110" y2="34" stroke="rgba(255,255,255,.55)" stroke-width="2"/>'
        f'<text x="110" y="98" text-anchor="middle" fill="#F2F6F8" '
        f'style="font-family:Bricolage Grotesque,sans-serif;font-weight:700;font-size:44px">{p:.0%}</text>'
        '<text x="110" y="120" text-anchor="middle" fill="#84A0AE" '
        'style="font-family:Public Sans,sans-serif;font-size:11px">chance of churn</text>'
        "</svg>"
    )

    if levers:
        items = "".join(
            f'<div class="lever"><span>{t}</span><span class="to">{a:.0%}'
            f"<span>&minus;{round(d * 100)} pts</span></span></div>"
            for t, a, d in levers
        )
        lever_block = (
            '<div class="levers"><h4>Changes that lower the risk</h4>'
            + items
            + '<p class="fine">Each change is tested alone against the current profile. '
            "It shows how the model responds, not a guaranteed outcome.</p></div>"
        )
    else:
        lever_block = (
            '<div class="levers"><h4>Changes that lower the risk</h4>'
            '<p class="read" style="margin:0">None of the single changes tested lowers '
            "this customer's risk noticeably.</p></div>"
        )

    with right:
        st.markdown(
            f'<div class="result"><div class="verdict">{verdict}</div>'
            f'<p class="read">{read}</p>{gauge}'
            '<p class="gauge-note">The tick marks the 50% decision line</p>'
            f"{lever_block}</div>",
            unsafe_allow_html=True,
        )


# ------------------------------------------------------------------ csv upload
def prepare(raw):
    """Turn an uploaded table into model input. Returns (features, ok_mask)."""
    df = raw.copy()
    df.columns = df.columns.str.strip()

    # TotalCharges is the only column we can rebuild ourselves
    needed = [c for c in NUMERIC + list(CATEGORIES) if c != "TotalCharges"]
    missing = [c for c in needed if c not in df.columns]
    if missing:
        raise ValueError("Missing columns: " + ", ".join(missing))

    feats = pd.DataFrame(index=df.index)

    senior = df["SeniorCitizen"].astype(str).str.strip().str.lower()
    feats["SeniorCitizen"] = senior.map(
        {"0": 0, "0.0": 0, "no": 0, "false": 0, "1": 1, "1.0": 1, "yes": 1, "true": 1}
    )
    feats["tenure"] = pd.to_numeric(df["tenure"], errors="coerce")
    feats["MonthlyCharges"] = pd.to_numeric(df["MonthlyCharges"], errors="coerce")

    # blank TotalCharges shows up a lot for brand new customers
    if "TotalCharges" in df.columns:
        total = pd.to_numeric(df["TotalCharges"], errors="coerce")
    else:
        total = pd.Series(np.nan, index=df.index)
    feats["TotalCharges"] = total.fillna(feats["tenure"] * feats["MonthlyCharges"])

    for col, allowed in CATEGORIES.items():
        s = df[col].astype(str).str.strip()
        # the original telco export says "No phone service" / "No internet service",
        # the model only knows a plain "No"
        s = s.replace({"No phone service": "No", "No internet service": "No"})
        lookup = {v.lower(): v for v in allowed}
        feats[col] = s.str.lower().map(lookup)

    ok = feats.notna().all(axis=1)
    # no phone and no internet isn't a real customer
    ok &= ~((feats["PhoneService"] == "No") & (feats["InternetService"] == "No"))
    return feats, ok


@st.cache_data(show_spinner=False)
def score(raw):
    feats, ok = prepare(raw)
    result = raw.copy()
    result["churn_probability"] = np.nan
    if ok.any():
        good = feats[ok].astype({"SeniorCitizen": int, "tenure": int})
        result.loc[ok, "churn_probability"] = model.predict_proba(good)[:, 1].round(4)
    result["risk"] = pd.cut(
        result["churn_probability"], [0, SOME, HIGH, 1.01], labels=["Low", "Some risk", "High"], right=False
    )
    return result, int((~ok).sum())


def template_csv():
    example = {
        "customerID": "0001-DEMO",
        "gender": "Female",
        "SeniorCitizen": 0,
        "Partner": "Yes",
        "Dependents": "No",
        "tenure": 12,
        "PhoneService": "Yes",
        "MultipleLines": "No",
        "InternetService": "Fiber optic",
        "OnlineSecurity": "No",
        "OnlineBackup": "Yes",
        "DeviceProtection": "No",
        "TechSupport": "No",
        "StreamingTV": "Yes",
        "StreamingMovies": "No",
        "Contract": "Month-to-month",
        "PaperlessBilling": "Yes",
        "PaymentMethod": "Electronic check",
        "MonthlyCharges": 85.5,
        "TotalCharges": 1026.0,
    }
    return pd.DataFrame([example]).to_csv(index=False)


def batch_page():
    with st.container(border=True):
        st.markdown('<div class="sec">Upload a customer file</div>', unsafe_allow_html=True)
        st.markdown(
            '<div class="sec-note">One row per customer, with the same columns as the single-customer form. '
            "TotalCharges is optional and gets estimated if it's empty. Any extra columns "
            "(customer ID, an old Churn column) stay in the output untouched.</div>",
            unsafe_allow_html=True,
        )
        st.download_button("Download a template", template_csv(), "churn_template.csv", "text/csv")
        up = st.file_uploader("Customer CSV", type="csv", label_visibility="collapsed")

    if up is None:
        return

    try:
        raw = pd.read_csv(up)
        result, n_bad = score(raw)
    except ValueError as err:
        st.error(str(err))
        return
    except Exception:
        st.error("Couldn't read that file as a CSV.")
        return

    scored = result.dropna(subset=["churn_probability"])
    if scored.empty:
        st.error("None of the rows could be scored. Check the values against the template.")
        return
    if n_bad:
        st.warning(
            f"{n_bad} row(s) have empty or unrecognised values, or have neither phone nor internet, "
            "and were left unscored. Their probability is blank in the table and in the download."
        )

    high = int((scored["churn_probability"] >= HIGH).sum())
    m1, m2, m3 = st.columns(3)
    m1.metric("Customers scored", f"{len(scored):,}")
    m2.metric("Likely to leave", f"{high:,}", f"{high / len(scored):.0%} of the file", delta_color="off")
    m3.metric("Average churn probability", f"{scored['churn_probability'].mean():.0%}")

    st.write("")
    with st.columns([3, 2])[0]:
        show = choice("Show", ["All", "High", "Some risk", "Low"], "show", "All")
    view = result if show == "All" else result[result["risk"] == show]
    view = view.sort_values("churn_probability", ascending=False, na_position="last")

    table = view.copy()
    table["churn_probability"] = table["churn_probability"] * 100
    first = ["churn_probability", "risk"]
    table = table[first + [c for c in table.columns if c not in first]]
    st.dataframe(
        table,
        hide_index=True,
        use_container_width=True,
        column_config={
            "churn_probability": st.column_config.ProgressColumn(
                "Churn probability (%)", min_value=0, max_value=100, format="%.1f"
            ),
            "risk": "Risk",
        },
    )

    out = result.sort_values("churn_probability", ascending=False, na_position="last")
    st.download_button(
        "Download scored CSV", out.to_csv(index=False), "churn_scores.csv", "text/csv", type="primary"
    )


# ------------------------------------------------------------------ page
st.markdown('<h1 class="page-title">Customer churn risk</h1>', unsafe_allow_html=True)
st.markdown(
    '<p class="page-sub">Check one customer by hand, or upload a file and score everyone in it.</p>',
    unsafe_allow_html=True,
)

tab_one, tab_many = st.tabs(["One customer", "Upload a file"])
with tab_one:
    single_page()
with tab_many:
    batch_page()
