"""
Streamlit dashboard untuk Fraud Detection.

Dua mode, pilih di sidebar:

1. DIRECT (default) — model .joblib di-load langsung di proses Streamlit.
   Tidak butuh Flask, tidak butuh Hugging Face. Cukup:
       streamlit run streamlit_app.py

2. API FLASK — Streamlit memanggil HTTP POST /predict ke app.py.
       python app.py                     # terminal 1
       streamlit run streamlit_app.py    # terminal 2

Keduanya memakai logika yang sama (features/inference.py), jadi hasil identik.
"""

import json
import os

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
    """Mode direct: load model sekali per sesi Streamlit."""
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
    """Ringkasan environment + traceback, supaya error saat load model bisa didiagnosis."""
    import platform
    import traceback

    lines = [f"python   : {platform.python_version()} ({platform.platform()})"]
    for mod in ("joblib", "numpy", "sklearn", "pandas", "scipy"):
        try:
            m = __import__(mod)
            lines.append(f"{mod:<9}: {getattr(m, '__version__', '?')}")
        except Exception as me:
            lines.append(f"{mod:<9}: TIDAK ADA / gagal import ({type(me).__name__}: {me})")

    try:
        from features.inference import DEFAULT_MODEL_PATH, DEFAULT_PREPROCESSOR_PATH

        paths = (("model", DEFAULT_MODEL_PATH), ("preprocessor", DEFAULT_PREPROCESSOR_PATH))
    except Exception as ie:
        lines.append(f"features.inference: gagal import ({type(ie).__name__}: {ie})")
        paths = ((
            "model",
            os.path.join(BASE_DIR, "models", "ensemble_model_enhanced.joblib"),
        ), (
            "preprocessor",
            os.path.join(BASE_DIR, "models", "preprocessor_enhanced.joblib"),
        ))

    for label, path in paths:
        if os.path.exists(path):
            lines.append(f"{label:<9}: ada, {os.path.getsize(path) / 1e6:.1f} MB -> {path}")
        else:
            lines.append(f"{label:<9}: TIDAK ADA -> {path}")

    lines.append("--- traceback ---")
    lines.extend(traceback.format_exception(type(exc), exc, exc.__traceback__))
    return "\n".join(lines)


# ====================== SIDEBAR ======================
st.sidebar.header("⚙️ Mode")
mode = st.sidebar.radio(
    "Sumber prediksi",
    ["Direct (model lokal)", "API Flask"],
    index=0,
    help="Direct = tanpa Flask/Hugging Face. API = lewat app.py.",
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
        st.sidebar.error("API tidak terjangkau")
        st.sidebar.caption(str(info))
        st.sidebar.info(
            "Mode **API Flask** butuh server `app.py` yang hidup terpisah " +
            "(port 5001). Server itu tidak ikut ter-deploy di Streamlit " +
            "Cloud, jadi di sini pakai **Direct (model lokal)**.\n\n" +
            "Untuk mode API, jalankan di terminal: `python app.py`"
        )
else:
    try:
        p = load_predictor()
        st.sidebar.success("Model lokal siap")
        from features.inference import HIGH_RISK

        st.sidebar.caption(
            f"threshold REVIEW ≥ {p.threshold:.2f} · "
            f"BLOCK ≥ {HIGH_RISK:.2f} · explainer: {'aktif' if p.explainer else 'nonaktif'}"
        )
    except Exception as e:
        st.sidebar.error(f"Gagal load model: {type(e).__name__}: {e}")
        with st.sidebar.expander("🔧 Diagnostik environment"):
            st.code(load_diagnostics(e), language="text")

if "history" not in st.session_state:
    st.session_state.history = []


# ====================== FORM ======================
CATS = load_categories()


def cat_select(label, field, default_index=0, help=None, empty_label="(kosong)"):
    options = [empty_label] + CATS.get(field, [])
    idx = default_index if default_index < len(options) else 0
    value = st.selectbox(label, options, index=idx, help=help)
    return None if value == empty_label else value


st.title("🛡️ Fraud Detection Dashboard")
st.caption(
    "Mode direct: Streamlit → model lokal. Mode API: Streamlit → Flask `/predict`."
)

with st.form("predict_form"):
    tab_trx, tab_cust, tab_merch, tab_adv = st.tabs(
        ["💳 Transaksi", "👤 Customer", "🏪 Merchant", "🔧 Lanjutan"]
    )

    with tab_trx:
        c1, c2 = st.columns(2)
        loc_opts = ["(pakai ID angka)"] + CATS.get("location", [])
        # index=1: default ke state nyata, bukan "(pakai ID angka)", supaya
        # fitur location benar-benar terisi (kalau kosong model kehilangan sinyal).
        loc_choice = c1.selectbox(
            "Location",
            loc_opts,
            index=1 if len(loc_opts) > 1 else 0,
            help="Pilih nama state lengkap (Alabama, New York, ...)",
        )
        if loc_choice == "(pakai ID angka)":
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
            use_now = st.checkbox("Pakai jam & hari ini", value=True)
            if use_now:
                hour_of_day = day_of_week = None
                st.caption("hour_of_day / day_of_week diambil dari waktu sekarang")
            else:
                hour_of_day = st.slider("Hour of day", 0, 23, 12)
                day_of_week = st.selectbox(
                    "Day of week",
                    options=list(range(7)),
                    index=0,
                    format_func=lambda i: [
                        "Senin", "Selasa", "Rabu", "Kamis", "Jumat", "Sabtu", "Minggu"
                    ][i],
                )

    with tab_cust:
        c1, c2, c3 = st.columns(3)
        age = c1.number_input("Age", min_value=0, max_value=120, value=40, step=1)
        customer_gender = c2.selectbox(
            "Gender", ["(kosong)"] + CATS.get("customer_gender", []), index=0
        )
        customer_gender = None if customer_gender == "(kosong)" else customer_gender
        customer_job = c3.selectbox(
            "Job", ["(kosong)"] + CATS.get("customer_job", []), index=0
        )
        customer_job = None if customer_job == "(kosong)" else customer_job

        c4, c5, c6 = st.columns(3)
        customer_place_name = c4.selectbox(
            "Place name", ["(kosong)"] + CATS.get("customer_place_name", []), index=0
        )
        customer_place_name = (
            None if customer_place_name == "(kosong)" else customer_place_name
        )
        customer_zip_code = c5.selectbox(
            "Zip code", ["(kosong)"] + CATS.get("customer_zip_code", []), index=0
        )
        customer_zip_code = (
            None if customer_zip_code == "(kosong)" else customer_zip_code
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
            help="0 = tidak diketahui (distance jadi 0)",
        )
        customer_long = c11.number_input(
            "Customer long", value=-118.24, step=0.01, format="%.4f"
        )

    with tab_merch:
        c1, c2 = st.columns(2)
        merchant_name = c1.selectbox(
            "Merchant name", ["(kosong)"] + CATS.get("merchant_name", []), index=0
        )
        merchant_name = None if merchant_name == "(kosong)" else merchant_name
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
            "Agregat dari data training (opsional). Kalau 0, fitur turunan seperti "
            "amount_deviation_from_location_mean tidak dihitung."
        )
        c1, c2 = st.columns(2)
        fraud_rate_by_location = c1.number_input(
            "Fraud rate by location", min_value=0.0, max_value=1.0, value=0.0,
            step=0.01, format="%.3f",
        )
        mean_amount_by_location = c2.number_input(
            "Mean amount by location", min_value=0.0, value=0.0, step=10.0
        )

    submitted = st.form_submit_button("🔍 Cek Transaksi", width="stretch")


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
            f"API Flask di `{api_url}` tidak terjangkau, jadi prediksi tidak " +
            "dijalankan. Mode ini butuh server `app.py` yang berjalan terpisah " +
            "— server itu **tidak** ikut ter-deploy di Streamlit Cloud.\n\n" +
            "Pakai **Direct (model lokal)** di sidebar, atau jalankan " +
            "`python app.py` lalu isi Base URL yang benar."
        )
    else:
        try:
            if mode == "API Flask":
                res = predict_via_api(api_url, payload)
            else:
                res = predict_direct(payload)
        except Exception as e:
            st.error(f"Prediksi gagal: {e}")
            res = None

    if res:
        prob = float(res.get("fraud_probability", 0.0))
        decision = res.get("decision", "-")

        calib = res.get("calibrated_probability")
        if calib is None:
            m1, m2, m3 = st.columns(3)
            m1.metric("Risk Score", f"{prob:.2%}", help="Skor model mentah (0-1)")
            m2.metric("Decision", decision)
            m3.metric("Latency", f"{res.get('latency_ms', 0)} ms")
        else:
            m1, m2, m3, m4 = st.columns(4)
            m1.metric(
                "Estimasi peluang fraud",
                f"{calib:.2%}",
                help="Terkalibrasi pada data uji: 2,1% berarti dari 100 transaksi "
                "serisiko ini, ~2 memang fraud.",
            )
            m2.metric("Risk Score", f"{prob:.2%}", help="Skor model mentah, dipakai untuk keputusan")
            m3.metric("Decision", decision)
            m4.metric("Latency", f"{res.get('latency_ms', 0)} ms")

        if decision == "BLOCK":
            st.error("🚫 BLOCK — transaksi ditolak")
        elif decision == "REVIEW":
            st.warning("⚠️ REVIEW — perlu pengecekan manual")
        else:
            st.success("✅ ALLOW — transaksi aman")

        st.progress(min(max(prob, 0.0), 1.0))

        factors = res.get("top_factors") or []
        if factors:
            st.subheader("🔎 Faktor paling berpengaruh")
            rows = [
                {
                    "Fitur": f["feature"],
                    "Nilai": f.get("value"),
                    "Arah": "🔺 menaikkan risiko"
                    if f["direction"] == "increases_risk"
                    else "🔻 menurunkan risiko",
                    "Porsi pengaruh": float(f["share"]),
                    "Kontribusi": float(f["contribution"]),
                }
                for f in factors
            ]
            st.dataframe(
                rows,
                width="stretch",
                hide_index=True,
                column_config={
                    "Porsi pengaruh": st.column_config.ProgressColumn(
                        "Porsi pengaruh", min_value=0.0, max_value=1.0, format="%.1f%%"
                    ),
                    "Kontribusi": st.column_config.NumberColumn(format="%.4f"),
                },
            )
            st.bar_chart(
                [{"Fitur": f["feature"], "Kontribusi": float(f["contribution"])} for f in factors],
                x="Fitur",
                y="Kontribusi",
                horizontal=True,
            )
            st.caption(res.get("explanation_note", ""))

        with st.expander("Payload terkirim & raw response"):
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

if st.session_state.history:
    st.subheader("📜 Riwayat prediksi (sesi ini)")
    st.dataframe(st.session_state.history, width="stretch", hide_index=True)
    if st.button("Hapus riwayat"):
        st.session_state.history = []
        st.rerun()
