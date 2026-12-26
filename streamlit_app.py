"""
Streamlit dashboard for fraud detection.

Two modes, pick one in the sidebar:

1. DIRECT (default) - the .joblib model is loaded inside the Streamlit process.
   No Flask, no Hugging Face. All you need:
       streamlit run streamlit_app.py

2. API FLASK - Streamlit sends HTTP POST /predict to app.py.
       python app.py                     # terminal 1
       streamlit run streamlit_app.py    # terminal 2

Both use the same logic in features/inference.py, so the result is identical.
"""

import json
import os

import altair as alt
import pandas as pd
import requests
import streamlit as st

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CATEGORIES_PATH = os.path.join(BASE_DIR, "features", "categories.json")

DEFAULT_API_URL = os.getenv("FRAUD_API_URL", "http://127.0.0.1:5001")
TIMEOUT = 15

st.set_page_config(page_title="Fraud Detection", page_icon="🛡️", layout="wide")


# ====================== LOADERS ======================
@st.cache_resource(show_spinner="Memuat model...")
def load_predictor():
    """Direct mode: load the model once per Streamlit session."""
    from features.inference import FraudPredictor

    return FraudPredictor.from_default_paths()


@st.cache_data
def load_categories():
    try:
        with open(CATEGORIES_PATH, encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {}


def api_health(base_url):
    try:
        r = requests.get(f"{base_url}/health", timeout=5)
        r.raise_for_status()
        return True, r.json()
    except Exception as e:
        return False, str(e)


def predict_via_api(base_url, payload):
    r = requests.post(f"{base_url}/predict", json=payload, timeout=TIMEOUT)
    if r.status_code != 200:
        try:
            detail = r.json()
        except ValueError:
            detail = r.text[:400]
        raise RuntimeError(f"HTTP {r.status_code}: {detail}")
    return r.json()


def predict_direct(payload):
    predictor = load_predictor()
    from schemas.request_schema import PredictRequest

    clean = PredictRequest(**payload).model_dump()
    return predictor.predict(clean)


def load_diagnostics(exc: BaseException) -> str:
    """Environment summary plus traceback, so a model load failure can be diagnosed."""
    import platform
    import traceback

    lines = [f"python   : {platform.python_version()} ({platform.platform()})"]
    for mod in ("joblib", "numpy", "sklearn", "pandas", "scipy"):
        try:
            m = __import__(mod)
            lines.append(f"{mod:<9}: {getattr(m, '__version__', '?')}")
        except Exception as me:
            lines.append(f"{mod:<9}: MISSING / import failed ({type(me).__name__}: {me})")

    try:
        from features.inference import DEFAULT_MODEL_PATH, DEFAULT_PREPROCESSOR_PATH

        paths = (("model", DEFAULT_MODEL_PATH), ("preprocessor", DEFAULT_PREPROCESSOR_PATH))
    except Exception as ie:
        lines.append(f"features.inference: import failed ({type(ie).__name__}: {ie})")
        paths = ((
            "model",
            os.path.join(BASE_DIR, "models", "ensemble_model_enhanced.joblib"),
        ), (
            "preprocessor",
            os.path.join(BASE_DIR, "models", "preprocessor_enhanced.joblib"),
        ))

    for label, path in paths:
        if os.path.exists(path):
            lines.append(f"{label:<9}: found, {os.path.getsize(path) / 1e6:.1f} MB -> {path}")
        else:
            lines.append(f"{label:<9}: MISSING -> {path}")

    lines.append("--- traceback ---")
    lines.extend(traceback.format_exception(type(exc), exc, exc.__traceback__))
    return "\n".join(lines)


# ====================== SIDEBAR ======================
st.sidebar.header("⚙️ Mode")
mode = st.sidebar.radio(
    "Prediction source",
    ["Direct (local model)", "API Flask"],
    index=0,
    help="Direct = no Flask, no Hugging Face. API = through app.py.",
)

api_url = DEFAULT_API_URL
api_ok = True
if mode == "API Flask":
    api_url = st.sidebar.text_input("Base URL Flask", value=DEFAULT_API_URL).rstrip("/")
    api_ok, info = api_health(api_url)
    if api_ok:
        st.sidebar.success("API online")
        st.sidebar.json(info)
    else:
        st.sidebar.error("API is unreachable")
        st.sidebar.caption(str(info))
        st.sidebar.info(
            "**API Flask** mode needs `app.py` running separately " +
            "(port 5001). That server is not deployed to Streamlit " +
            "Cloud, so use **Direct (local model)** there.\n\n" +
            "For API mode, run this in a terminal: `python app.py`"
        )
else:
    try:
        p = load_predictor()
        st.sidebar.success("Local model ready")
        from features.inference import HIGH_RISK

        st.sidebar.caption(
            f"threshold REVIEW ≥ {p.threshold:.2f} · "
            f"BLOCK ≥ {HIGH_RISK:.2f} · explainer: {'active' if p.explainer else 'inactive'}"
        )
    except Exception as e:
        st.sidebar.error(f"Model failed to load: {type(e).__name__}: {e}")
        with st.sidebar.expander("🔧 Environment diagnostics"):
            st.code(load_diagnostics(e), language="text")

if "history" not in st.session_state:
    st.session_state.history = []


# ====================== DASHBOARD ======================
THEME_CSS = """
<style>
/* Palette, shadows and radii copied from frontend/fraud_detection_frontend.html so
   the Streamlit page looks like the HTML dashboard. */
:root {
  --primary-color:#2c3e50; --secondary-color:#3498db; --success-color:#27ae60;
  --danger-color:#e74c3c; --warning-color:#f39c12; --info-color:#17a2b8;
  --light-bg:#f8f9fa; --border-radius:10px; --box-shadow:0 5px 15px rgba(0,0,0,.1);
}
.stApp { background:#f5f7fa; }
.block-container { padding-top:1.4rem; max-width:1400px; }
h1, h2, h3, h4 { color:var(--primary-color); }

/* white header bar with the round logo */
.old-header {display:flex; align-items:center; gap:15px; background:#fff;
  border-radius:var(--border-radius); box-shadow:0 2px 10px rgba(0,0,0,.1);
  padding:15px 25px; margin-bottom:18px}
.old-header .logo-icon {background:var(--primary-color); color:#fff; width:50px; height:50px;
  border-radius:50%; display:flex; align-items:center; justify-content:center; font-size:1.5rem}
.old-header h1 {font-size:1.8rem; margin:0; padding:0; color:var(--primary-color)}
.old-header p {font-size:.9rem; color:#666; margin:0}

/* dashboard cards: white, coloured top border, round icon */
.kpi-row {display:flex; gap:20px; flex-wrap:wrap; margin:10px 0 25px}
.kpi {flex:1 1 200px; background:#fff; border-radius:var(--border-radius); padding:25px;
  box-shadow:var(--box-shadow); border-top:4px solid transparent; transition:all .3s ease}
.kpi:hover {transform:translateY(-3px)}
.kpi .ico {width:60px; height:60px; border-radius:50%; display:flex; align-items:center;
  justify-content:center; font-size:1.8rem; color:#fff; margin-bottom:20px}
.kpi .val {font-size:2.5rem; font-weight:700; margin-bottom:5px; color:var(--primary-color)}
.kpi .lab {color:#666; font-size:1rem}
.kpi.fraud {border-top-color:var(--danger-color)}  .kpi.fraud .ico {background:var(--danger-color)}
.kpi.safe  {border-top-color:var(--success-color)} .kpi.safe .ico  {background:var(--success-color)}
.kpi.total {border-top-color:var(--warning-color)} .kpi.total .ico {background:var(--warning-color)}
.kpi.auc   {border-top-color:var(--info-color)}    .kpi.auc .ico   {background:var(--info-color)}

/* the form sits in a white card, like .prediction-form-container */
div[data-testid="stForm"] {background:#fff; border-radius:var(--border-radius);
  padding:30px; box-shadow:var(--box-shadow); border:none}

/* buttons: .btn metrics */
.stButton > button, .stFormSubmitButton > button {border-radius:var(--border-radius);
  font-weight:600; padding:14px 30px; border:none}

/* metrics become .detail-box */
div[data-testid="stMetric"] {background:var(--light-bg); border-radius:var(--border-radius);
  border-left:4px solid var(--secondary-color); padding:20px 24px}

/* tabs */
.stTabs [data-baseweb="tab-list"] {gap:8px; border-bottom:2px solid #f0f0f0}
.stTabs [data-baseweb="tab"] {font-weight:600}
.stTabs [aria-selected="true"] {color:var(--secondary-color) !important}

/* charts and tables in white cards */
div[data-testid="stDataFrame"], div[data-testid="stVegaLiteChart"] {
  background:#fff; border-radius:var(--border-radius); padding:15px; box-shadow:var(--box-shadow)}
</style>
"""

DECISIONS = ("ALLOW", "REVIEW", "BLOCK")
DECISION_COLORS = {"ALLOW": "#27ae60", "REVIEW": "#f39c12", "BLOCK": "#e74c3c"}


@st.cache_data
def load_model_metrics() -> dict:
    """AUC / PR-AUC of the shipped model, from models/metrics.json."""
    try:
        with open(os.path.join(BASE_DIR, "models", "metrics.json"), encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {}


def server_decision_counts(base_url: str):
    """Totals from the Flask /metrics endpoint, or None if it is unreachable."""
    try:
        response = requests.get(f"{base_url}/metrics", timeout=5)
        response.raise_for_status()
    except Exception:
        return None

    counts = {d: 0 for d in DECISIONS}
    for line in response.text.splitlines():
        if line.startswith('fraud_predictions_total{decision="'):
            decision = line.split('decision="')[1].split('"')[0]
            if decision in counts:
                counts[decision] = int(float(line.rsplit(" ", 1)[1]))
    return counts


def render_kpi_cards(counts: dict, metrics: dict) -> None:
    fraudulent = counts["REVIEW"] + counts["BLOCK"]
    total = sum(counts.values())
    auc = metrics.get("auc_roc")
    pr_auc = metrics.get("pr_auc")

    st.markdown(
        f"""
<div class="kpi-row">
  <div class="kpi fraud">
    <div class="ico">&#128680;</div>
    <div class="val">{fraudulent}</div>
    <div class="lab">Fraudulent Transactions</div>
  </div>
  <div class="kpi safe">
    <div class="ico">&#9989;</div>
    <div class="val">{counts['ALLOW']}</div>
    <div class="lab">Legitimate Transactions</div>
  </div>
  <div class="kpi total">
    <div class="ico">&#128202;</div>
    <div class="val">{total}</div>
    <div class="lab">Total Transactions</div>
  </div>
  <div class="kpi auc">
    <div class="ico">&#127919;</div>
    <div class="val">{auc if auc is not None else 'n/a'}</div>
    <div class="lab">Model AUC-ROC &middot; PR-AUC {pr_auc if pr_auc is not None else 'n/a'}</div>
  </div>
</div>
""",
        unsafe_allow_html=True,
    )


def decision_donut(counts: dict) -> alt.Chart:
    frame = pd.DataFrame({"decision": list(DECISIONS), "count": [counts[d] for d in DECISIONS]})
    return (
        alt.Chart(frame)
        .mark_arc(innerRadius=62, outerRadius=104)
        .encode(
            theta=alt.Theta("count:Q"),
            color=alt.Color(
                "decision:N",
                scale=alt.Scale(
                    domain=list(DECISIONS),
                    range=[DECISION_COLORS[d] for d in DECISIONS],
                ),
                legend=alt.Legend(title=None),
            ),
            tooltip=["decision", "count"],
        )
        .properties(height=230)
    )


MODEL_METRICS = load_model_metrics()


# ====================== FORM ======================
CATS = load_categories()


def cat_select(label, field, default_index=0, help=None, empty_label="(empty)"):
    options = [empty_label] + CATS.get(field, [])
    idx = default_index if default_index < len(options) else 0
    value = st.selectbox(label, options, index=idx, help=help)
    return None if value == empty_label else value


st.markdown(THEME_CSS, unsafe_allow_html=True)

st.markdown(
    """
<div class="old-header">
  <div class="logo-icon">&#128737;</div>
  <div>
    <h1>Fraud Detection System</h1>
    <p>Direct mode: Streamlit &rarr; local model. API mode: Streamlit &rarr; Flask <code>/predict</code>.</p>
  </div>
</div>
""",
    unsafe_allow_html=True,
)


# KPI + donut dirender di bawah hasil prediksi, supaya angkanya sudah termasuk
# prediksi yang baru saja dijalankan.

with st.form("predict_form"):
    tab_trx, tab_cust, tab_merch, tab_adv = st.tabs(
        ["💳 Transaction", "👤 Customer", "🏪 Merchant", "🔧 Advanced"]
    )

    with tab_trx:
        c1, c2 = st.columns(2)
        loc_opts = ["(use numeric ID)"] + CATS.get("location", [])
        # index=1: default to a real state instead of "(use numeric ID)", so the
        # location feature is actually filled in. Left empty, the model loses that
        # signal altogether.
        loc_choice = c1.selectbox(
            "Location",
            loc_opts,
            index=1 if len(loc_opts) > 1 else 0,
            help="Pick the full state name (Alabama, New York, ...)",
        )
        if loc_choice == "(use numeric ID)":
            location = c1.number_input("Location ID", min_value=0, value=1, step=1)
        else:
            location = loc_choice
        amount = c2.number_input(
            "Amount", min_value=1.0, value=250.0, step=10.0, format="%.2f"
        )

        c3, c4 = st.columns(2)
        with c3:
            transaction_type = cat_select("Transaction type", "transaction_type", 2)
            transaction_category = cat_select(
                "Transaction category", "transaction_category", 2
            )
        with c4:
            use_now = st.checkbox("Use current hour and day", value=True)
            if use_now:
                hour_of_day = day_of_week = None
                st.caption("hour_of_day / day_of_week come from the current time")
            else:
                hour_of_day = st.slider("Hour of day", 0, 23, 12)
                day_of_week = st.selectbox(
                    "Day of week",
                    options=list(range(7)),
                    index=0,
                    format_func=lambda i: [
                        "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"
                    ][i],
                )

    with tab_cust:
        c1, c2, c3 = st.columns(3)
        age = c1.number_input("Age", min_value=0, max_value=120, value=40, step=1)
        customer_gender = c2.selectbox(
            "Gender", ["(empty)"] + CATS.get("customer_gender", []), index=0
        )
        customer_gender = None if customer_gender == "(empty)" else customer_gender
        customer_job = c3.selectbox(
            "Job", ["(empty)"] + CATS.get("customer_job", []), index=0
        )
        customer_job = None if customer_job == "(empty)" else customer_job

        c4, c5, c6 = st.columns(3)
        customer_place_name = c4.selectbox(
            "Place name", ["(empty)"] + CATS.get("customer_place_name", []), index=0
        )
        customer_place_name = (
            None if customer_place_name == "(empty)" else customer_place_name
        )
        customer_zip_code = c5.selectbox(
            "Zip code", ["(empty)"] + CATS.get("customer_zip_code", []), index=0
        )
        customer_zip_code = (
            None if customer_zip_code == "(empty)" else customer_zip_code
        )
        customer_city_population = c6.number_input(
            "City population", min_value=0, value=5000, step=1000
        )

        c7, c8, c9 = st.columns(3)
        customer_no_transactions = c7.number_input(
            "No. transactions", min_value=0, value=4, step=1
        )
        customer_no_orders = c8.number_input(
            "No. orders", min_value=0, value=3, step=1
        )
        customer_no_payments = c9.number_input(
            "No. payments", min_value=0, value=5, step=1
        )

        c10, c11 = st.columns(2)
        customer_lat = c10.number_input(
            "Customer lat", value=34.05, step=0.01, format="%.4f",
            help="0 = unknown, the distance then becomes 0",
        )
        customer_long = c11.number_input(
            "Customer long", value=-118.24, step=0.01, format="%.4f"
        )

    with tab_merch:
        c1, c2 = st.columns(2)
        merchant_name = c1.selectbox(
            "Merchant name", ["(empty)"] + CATS.get("merchant_name", []), index=0
        )
        merchant_name = None if merchant_name == "(empty)" else merchant_name
        merchant_id = c2.number_input("Merchant ID", min_value=0.0, value=500.0, step=1.0)

        c3, c4 = st.columns(2)
        merchant_lat = c3.number_input(
            "Merchant lat", value=34.06, step=0.01, format="%.4f"
        )
        merchant_long = c4.number_input(
            "Merchant long", value=-118.25, step=0.01, format="%.4f"
        )

    with tab_adv:
        st.caption(
            "Aggregates from the training data (optional). Left at 0, derived "
            "features such as amount_deviation_from_location_mean stay empty."
        )
        c1, c2 = st.columns(2)
        fraud_rate_by_location = c1.number_input(
            "Fraud rate by location", min_value=0.0, max_value=1.0, value=0.0,
            step=0.01, format="%.3f",
        )
        mean_amount_by_location = c2.number_input(
            "Mean amount by location", min_value=0.0, value=0.0, step=10.0
        )

    submitted = st.form_submit_button("🔍 Check Transaction", width="stretch")


# ====================== PREDICT ======================
if submitted:
    payload = {
        "location": location,
        "amount": float(amount),
        "transaction_type": transaction_type,
        "transaction_category": transaction_category,
        "hour_of_day": hour_of_day,
        "day_of_week": day_of_week,
        "age": int(age),
        "customer_gender": customer_gender,
        "customer_job": customer_job,
        "customer_place_name": customer_place_name,
        "customer_zip_code": customer_zip_code,
        "customer_city_population": float(customer_city_population),
        "customer_no_transactions": float(customer_no_transactions),
        "customer_no_orders": float(customer_no_orders),
        "customer_no_payments": float(customer_no_payments),
        "customer_lat": float(customer_lat),
        "customer_long": float(customer_long),
        "merchant_name": merchant_name,
        "merchant_id": float(merchant_id),
        "merchant_lat": float(merchant_lat),
        "merchant_long": float(merchant_long),
        "fraud_rate_by_location": float(fraud_rate_by_location),
        "mean_amount_by_location": float(mean_amount_by_location),
    }

    res = None
    if mode == "API Flask" and not api_ok:
        st.error(
            f"API Flask at `{api_url}` is unreachable, so no prediction was made. " +
            "This mode needs `app.py` running separately, and that server is **not** " +
            "part of the Streamlit Cloud deployment.\n\n" +
            "Switch to **Direct (local model)** in the sidebar, or run " +
            "`python app.py` and point the Base URL at it."
        )
    else:
        try:
            if mode == "API Flask":
                res = predict_via_api(api_url, payload)
            else:
                res = predict_direct(payload)
        except Exception as e:
            st.error(f"Prediction failed: {e}")
            res = None

    if res:
        prob = float(res.get("fraud_probability", 0.0))
        decision = res.get("decision", "-")

        calib = res.get("calibrated_probability")
        if calib is None:
            m1, m2, m3 = st.columns(3)
            m1.metric("Risk Score", f"{prob:.2%}", help="Raw model score (0-1)")
            m2.metric("Decision", decision)
            m3.metric("Latency", f"{res.get('latency_ms', 0)} ms")
        else:
            m1, m2, m3, m4 = st.columns(4)
            m1.metric(
                "Estimated fraud probability",
                f"{calib:.2%}",
                help="Calibrated on the test split: 2.1% means about 2 of 100 "
                "transactions this risky really were fraud.",
            )
            m2.metric("Risk Score", f"{prob:.2%}", help="Raw model score, this drives the decision")
            m3.metric("Decision", decision)
            m4.metric("Latency", f"{res.get('latency_ms', 0)} ms")

        if decision == "BLOCK":
            st.error("🚫 BLOCK — transaction declined")
        elif decision == "REVIEW":
            st.warning("⚠️ REVIEW — needs a manual check")
        else:
            st.success("✅ ALLOW — looks fine")

        st.progress(min(max(prob, 0.0), 1.0))

        factors = res.get("top_factors") or []
        if factors:
            st.subheader("🔎 Strongest factors")
            rows = [
                {
                    "Feature": f["feature"],
                    "Value": f.get("value"),
                    "Direction": "🔺 raises risk"
                    if f["direction"] == "increases_risk"
                    else "🔻 lowers risk",
                    "Share": float(f["share"]),
                    "Contribution": float(f["contribution"]),
                }
                for f in factors
            ]
            st.dataframe(
                rows,
                width="stretch",
                hide_index=True,
                column_config={
                    "Share": st.column_config.ProgressColumn(
                        "Share", min_value=0.0, max_value=1.0, format="%.1f%%"
                    ),
                    "Contribution": st.column_config.NumberColumn(format="%.4f"),
                },
            )
            st.bar_chart(
                [{"Feature": f["feature"], "Contribution": float(f["contribution"])} for f in factors],
                x="Feature",
                y="Contribution",
                horizontal=True,
            )
            st.caption(res.get("explanation_note", ""))

        with st.expander("Request sent & raw response"):
            st.json({"request": payload, "response": res})

        st.session_state.history.insert(
            0,
            {
                "mode": mode,
                "location": location,
                "amount": float(amount),
                "fraud_probability": prob,
                "decision": decision,
                "latency_ms": res.get("latency_ms"),
            },
        )

session_counts = {d: 0 for d in DECISIONS}
for row in st.session_state.history:
    if row.get("decision") in session_counts:
        session_counts[row["decision"]] += 1

if sum(session_counts.values()):
    render_kpi_cards(session_counts, MODEL_METRICS)

    left, right = st.columns([1, 2])
    with left:
        st.altair_chart(
            decision_donut(session_counts),
            width="content",
            alt="Decision distribution for this session",
        )
    with right:
        if mode == "API Flask" and api_ok:
            server_counts = server_decision_counts(api_url)
            if server_counts is not None:
                st.caption(
                    "Flask `/metrics`, since the server started: "
                    f"ALLOW {server_counts['ALLOW']} · "
                    f"REVIEW {server_counts['REVIEW']} · "
                    f"BLOCK {server_counts['BLOCK']}"
                )
        st.caption(
            "Counts above are from this session. Model AUC and PR-AUC come from "
            "`models/metrics.json`."
        )
else:
    render_kpi_cards(session_counts, MODEL_METRICS)
    st.caption("Run a prediction to fill the chart.")

if st.session_state.history:
    st.subheader("📜 Prediction history (this session)")
    st.dataframe(st.session_state.history, width="stretch", hide_index=True)
    if st.button("Clear history"):
        st.session_state.history = []
        st.rerun()
