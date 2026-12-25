# Fraud Detection API

A fraud detection service for card transactions. The model is a scikit-learn
ensemble that was trained offline; the trained artifacts live in `models/` as
joblib files, so the repo runs as-is. You do not need the dataset or a training
step to start it.

There are two entry points and they share the same logic from
`features/inference.py`:

- `streamlit_app.py` — the UI, and what gets deployed to Streamlit Cloud.
- `app.py` — a Flask REST API with `/predict` and `/health`.

## Running locally

Python 3.12 is what this was built and tested on. Other versions can fail when
unpickling the model (see Deploy below).

```bash
python -m venv .venv
source .venv/Scripts/activate        # Windows, Git Bash
# source .venv/bin/activate          # Linux and macOS
pip install -r requirements.txt
```

Streamlit UI:

```bash
streamlit run streamlit_app.py       # http://localhost:8501
```

API:

```bash
python app.py                        # http://127.0.0.1:5001
curl http://127.0.0.1:5001/health
```

## Request format

`location` and `amount` are required. Everything else is optional: transaction
category, hour of day, age, merchant fields, per-location aggregates. The full
list of fields is in `schemas/request_schema.py`. Fields you leave out get safe
defaults from `features/feature_builder.py`.

```bash
curl -X POST http://127.0.0.1:5001/predict \
  -H "Content-Type: application/json" \
  -d '{"location": 1, "amount": 250.0}'
```

The response:

```json
{
  "fraud_probability": 0.0321,
  "is_fraud": false,
  "decision": "ALLOW",
  "threshold": 0.6,
  "latency_ms": 12.4,
  "top_factors": []
}
```

`fraud_probability` is the raw model score and it is what the decision is based
on. When the calibrator is available the response also carries
`calibrated_probability`, which is the one to read as a real probability.

Decision comes from two thresholds, both settable by env var so you do not have
to edit code to tune them:

| Env var | Default | Meaning |
|---|---|---|
| `FRAUD_REVIEW_THRESHOLD` | `0.6` | at or above this, decision is `REVIEW` |
| `FRAUD_BLOCK_THRESHOLD` | `0.85` | at or above this, decision is `BLOCK` |

Below the review threshold the decision is `ALLOW`. The cost curve I used to
pick these numbers is in `artifacts/reports/evaluasi-model.html`.

## Tests

```bash
pip install -r requirements-dev.txt
pytest -q
```

Two tests. `tests/test_api.py` calls `/predict` through the Flask test client.
`tests/test_integration.py` starts the server in a subprocess and sends a real
request, which is why a full run takes about 40 seconds.

Load test with locust:

```bash
locust -f load_tests/locustfile.py --host http://127.0.0.1:5001
```

## Layout

| Path | What it is |
|---|---|
| `streamlit_app.py` | UI, the file deployed to Streamlit Cloud |
| `app.py` | Flask REST API |
| `features/` | inference, feature building, explainer, category lists |
| `models/` | model, preprocessor, calibrator |
| `schemas/` | request validation |
| `scripts/eval_model.py` | evaluates the model against the real test data |
| `artifacts/` | HTML evaluation reports |
| `frontend/`, `mobile/` | HTML/PWA frontend and a Capacitor scaffold, not maintained |
| `app/` | older code, not used by `app.py` |

`TUTORIAL.md` has a longer file-by-file map and the reasoning behind it.

## Deploy

Streamlit Community Cloud, short version in `DEPLOY_CEPAT.md`. Pick **Python
3.12** in the settings. numpy 2.2.6, scipy 1.15.3 and scikit-learn 1.6.1 have no
wheel for 3.14 yet, so the pip step fails there.

Container build:

```bash
docker build -t fraud-api .
docker run -p 5001:5001 fraud-api
```
