import sys
import os
import json
import time
import logging

from flask import Flask, request, jsonify, send_from_directory

from features.inference import FraudPredictor, THRESHOLD
from schemas.request_schema import PredictRequest
import observability

# .env is optional; the defaults in this file work without it.
try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:
    pass


# ======================
# PATH SETUP
# ======================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE_DIR)


# ======================
# APP INIT
# ======================
FRONTEND_DIR = os.path.join(BASE_DIR, "frontend")

# static_folder points at frontend/ so manifest.json, sw.js and the icons are
# served from the same origin as /predict. Serving the dashboard from the API
# itself is what removes the need for CORS headers.
app = Flask(__name__, static_folder=FRONTEND_DIR, static_url_path="")


# ======================
# LOGGING
# ======================
# one JSON line per event, see observability.py
observability.setup_logging()


# ======================
# SECURITY CONFIG
# ======================
API_KEY = os.getenv("FRAUD_API_KEY")
MAX_REQUEST_SIZE = int(os.getenv("FRAUD_MAX_REQUEST_SIZE", "10000"))  # 10 KB

# 30 requests per 60 seconds per IP. Raise it (or set it to 0 to turn it off)
# before a load test, otherwise every localhost request gets a 429.
RATE_LIMIT = int(os.getenv("FRAUD_RATE_LIMIT", "30"))
RATE_LIMIT_WINDOW = int(os.getenv("FRAUD_RATE_LIMIT_WINDOW", "60"))

rate_limit_store = {}


def is_rate_limited(client_ip: str) -> bool:
    if RATE_LIMIT <= 0:
        return False

    now = time.time()

    if client_ip not in rate_limit_store:
        rate_limit_store[client_ip] = []

    rate_limit_store[client_ip] = [
        t for t in rate_limit_store[client_ip]
        if now - t < RATE_LIMIT_WINDOW
    ]

    if len(rate_limit_store[client_ip]) >= RATE_LIMIT:
        return True

    rate_limit_store[client_ip].append(now)
    return False


# ======================
# GLOBAL API KEY GUARD
# ======================
@app.before_request
def check_api_key():
    # Only /predict is guarded. The dashboard, /health, /metrics and
    # /model-metrics are read only and stay public, so the browser can load the
    # page and the counters without holding a key.
    if request.path != "/predict":
        return

    # No key configured: the API is open. Fine locally, not for a public deployment.
    if not API_KEY:
        return

    if request.headers.get("X-API-KEY") != API_KEY:
        observability.record_reject("unauthorized")
        return jsonify({"error": "Unauthorized"}), 401


# ======================
# LOAD MODEL & PREPROCESSOR
# ======================
# The prediction logic lives in features/inference.py so the result matches
# the Streamlit direct mode, which does not go through HTTP.
predictor = FraudPredictor.from_default_paths()
model = predictor.model


# ======================
# HEALTH CHECK
# ======================
@app.route("/metrics", methods=["GET"])
def metrics():
    # Prometheus text format, no extra dependency on purpose.
    return (
        observability.render_metrics(model_loaded=model is not None),
        200,
        {"Content-Type": "text/plain; version=0.0.4; charset=utf-8"},
    )


@app.route("/", methods=["GET"])
def dashboard():
    return send_from_directory(FRONTEND_DIR, "fraud_detection_frontend.html")


@app.route("/model-metrics", methods=["GET"])
def model_metrics():
    # The numbers in models/metrics.json, so the dashboard never invents a score.
    path = os.path.join(BASE_DIR, "models", "metrics.json")
    try:
        with open(path, encoding="utf-8") as f:
            return jsonify(json.load(f))
    except FileNotFoundError:
        return jsonify({"error": "models/metrics.json not found"}), 404


@app.route("/health", methods=["GET"])
def health():
    return jsonify({
        "status": "ok",
        "model_loaded": model is not None,
        "explainer_active": predictor.explainer is not None,
        "threshold": THRESHOLD,
        "timestamp": time.time()
    })


# ======================
# PREDICT
# ======================
@app.route("/predict", methods=["POST"])
def predict():
    start_time = time.time()

    # ---------- REQUEST SIZE ----------
    if request.content_length and request.content_length > MAX_REQUEST_SIZE:
        observability.record_reject("payload_too_large")
        return jsonify({"error": "Request too large"}), 413

    # ---------- RATE LIMIT ----------
    client_ip = request.remote_addr or "unknown"
    if is_rate_limited(client_ip):
        observability.record_reject("rate_limited")
        return jsonify({"error": "Too many requests"}), 429

    # ---------- PARSE & VALIDATE ----------
    try:
        payload = request.get_json()
        req = PredictRequest(**payload)
        data = req.model_dump()
    except Exception as e:
        observability.record_reject("invalid_schema")
        return jsonify({
            "error": "Invalid request schema",
            "detail": str(e)
        }), 422

    # ---------- BUSINESS VALIDATION ----------
    amount = data.get("amount", 0)
    location = data.get("location")

    if amount <= 0 or amount > 100_000_000:
        return jsonify({"error": "Invalid amount value"}), 400

    if isinstance(location, bool) or location is None:
        return jsonify({"error": "Invalid location value"}), 400

    if isinstance(location, (int, float)) and location < 0:
        return jsonify({"error": "Invalid location value"}), 400

    # ---------- PREDICT ----------
    try:
        result = predictor.predict(data)
    except Exception as e:
        observability.log_event("predict_error", error=str(e))
        return jsonify({
            "error": "Preprocessing or prediction error",
            "detail": str(e)
        }), 500

    observability.record_decision(result["decision"], result["latency_ms"])
    observability.log_event(
        "fraud_decision",
        fraud_probability=result["fraud_probability"],
        decision=result["decision"],
        threshold=THRESHOLD,
        latency_ms=result["latency_ms"],
        amount=data.get("amount"),
        location=str(data.get("location")),
        took_ms=round((time.time() - start_time) * 1000, 2),
    )

    return jsonify(result)


# ======================
# RUN SERVER
# ======================
if __name__ == "__main__":
    app.run(debug=True, port=5001)
