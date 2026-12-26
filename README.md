# Fraud Detection API

URL : https://fraud-detection-api-8mngteay5qty8kramivp6t.streamlit.app/

A fraud detection service for card transactions. The model is a scikit-learn
ensemble that was trained offline; the trained artifacts live in `models/` as
joblib files, so the repo runs as-is. You do not need the dataset or a training
step to start it.

There are two entry points and they share the same logic from
`features/inference.py`:

- `streamlit_app.py` = the UI, and what gets deployed to Streamlit Cloud.
- `app.py` = a Flask REST API with `/predict` and `/health`.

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

API and dashboard:

```bash
python app.py                        # http://127.0.0.1:5001
curl http://127.0.0.1:5001/health
```

`http://127.0.0.1:5001/` serves the HTML dashboard (`frontend/`). It is served
by the API itself so the browser can call `/predict` without CORS, and it reads
its numbers from `/metrics` and `/model-metrics` instead of inventing them.

Settings come from environment variables. `cp .env.example .env` if you want a
file for them, everything has a working default (thresholds, rate limit, request
size, the API URL the UI points at).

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
pick these numbers is in `artifacts/reports/model-evaluation.html`.

## Tests

```bash
pip install -r requirements-dev.txt
pytest -q
```

Two tests. `tests/test_api.py` calls `/predict` through the Flask test client.
`tests/test_integration.py` starts the server in a subprocess and sends a real
request, which is why a full run takes about 40 seconds.

## Load test

```bash
locust -f load_tests/locustfile.py --host http://127.0.0.1:5001 \
    --headless -u 20 -r 5 -t 60s
```

Turn the rate limiter off first, otherwise every request from localhost gets a
429 after the first 30 and the result means nothing:

```bash
FRAUD_RATE_LIMIT=0 python app.py
```

Measured 25 Dec 2026: 20 users, ramp 5/s, 60 seconds, `python app.py` (Flask dev
server, one process) on the dev laptop, requests over localhost:

| Endpoint | Requests | Failures | Median | p95 | p99 | Max | req/s |
|---|---|---|---|---|---|---|---|
| `POST /predict` | 519 | 0 | 21 ms | 56 ms | 100 ms | 165 ms | 8.7 |
| `GET /health` | 55 | 0 | 4 ms | 18 ms | 34 ms | 34 ms | 0.9 |

Read those as a lower bound on a dev machine, not a capacity number. No network
hop, model already warm in memory, one process with threaded Flask. Raw file:
`load_tests/results/2026-12-25-20users-60s.csv`.

The model call itself reports 17 to 165 ms in `latency_ms`, the same range as
the response times above, so the HTTP layer adds little.

## Retraining

```bash
python scripts/train.py --rows 50000
```

The features are built with the same `build_features` the API uses, so a retrained
model cannot see a different feature set than the one it is scored with. The
script writes `preprocessor.joblib`, `ensemble.joblib` and `metrics.json` into
`models/candidate/`, which is gitignored: it never overwrites the model `app.py`
loads. Promoting is a manual step, on purpose.

On 50,000 rows of `fraudTrain.csv` (2.5 minutes): AUC 0.9579, PR-AUC 0.472. The
shipped model scores 0.9963 / 0.9753 because it was trained on the merged
three-dataset frame from the notebook, with more rows. This script only uses
`fraudTrain.csv`, so its numbers are the floor, not a replacement benchmark.

## Monitoring

Every log line the API writes is one JSON object, so it can be shipped to any
collector without a parser:

```json
{"ts": "2026-12-25T07:19:33Z", "level": "INFO", "logger": "fraud",
 "msg": "fraud_decision", "fraud_probability": 0.4919, "decision": "ALLOW",
 "threshold": 0.6, "latency_ms": 15.57, "amount": 250.0,
 "location": "1", "took_ms": 16.08}
```

`GET /metrics` returns Prometheus text format. Written by hand in
`observability.py` so there is no extra dependency:

| Metric | Type | What it counts |
|---|---|---|
| `fraud_predictions_total{decision}` | counter | decisions per outcome |
| `fraud_requests_rejected_total{reason}` | counter | 413, 429 and 422 before the model runs |
| `fraud_request_duration_seconds` | histogram | handling time, buckets 10ms to 1s |
| `fraud_model_loaded` | gauge | 1 when the model was loaded |
| `fraud_uptime_seconds` | gauge | process age |

Counters live in process memory, so they reset on restart, and each gunicorn
worker keeps its own copy: `-w 2` means two independent sets that never see each
other. That is fine for one container. If this ever runs on more than one
replica, counting from the log lines is the way to go instead.

```bash
curl http://127.0.0.1:5001/metrics
```

## Layout

| Path | What it is |
|---|---|
| `streamlit_app.py` | UI, the file deployed to Streamlit Cloud |
| `app.py` | Flask REST API |
| `observability.py` | JSON logging and the numbers behind `/metrics` |
| `features/` | inference, feature building, explainer, category lists |
| `models/` | model, preprocessor, calibrator. See `models/MODEL_CARD.md` for the metrics, thresholds and limitations |
| `schemas/` | request validation |
| `scripts/eval_model.py` | model evaluation on the real test data |
| `scripts/train.py` | retrains the ensemble from `data/fraudTrain.csv` |
| `artifacts/` | HTML evaluation reports |
| `load_tests/` | locust file and the recorded run |
| `frontend/`, `mobile/` | HTML/PWA dashboard served at `/` by `app.py`, plus a Capacitor scaffold. Streamlit stays the deployed UI |

## Troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| `FileNotFoundError: Model not found` | a `.joblib` file is missing from `models/` | `git status`, then `git checkout -- models/` |
| `No module named 'streamlit'` | ran the global Python instead of the venv | `.venv\Scripts\python.exe -m streamlit run streamlit_app.py` |
| `InconsistentVersionWarning` or unpickle failure | scikit-learn is not 1.6.1 | `pip install -r requirements.txt`, it pins the version |
| `No module named 'imblearn'` | the model needs imbalanced-learn | `pip install -r requirements.txt` |
| sidebar says the API is unreachable | Flask mode selected but nothing is listening | start `python app.py`, or switch back to Direct |
| `HTTP 429` | 30 requests per minute per IP | wait a minute, or set `FRAUD_RATE_LIMIT=0` |
| `HTTP 422` | payload still in the old `{"features": [...]}` shape | send `{"location": 1, "amount": 250.0}` |
| port 8501 already in use | an older Streamlit is still running | `--server.port 8502` |
| Streamlit Cloud: `No module named 'sklearn'` | `requirements.txt` is not at the repo root | keep it next to `streamlit_app.py` |


## Deploy

Streamlit Community Cloud, short version in `DEPLOY_FAST.md`. Pick **Python
3.12** in the settings. numpy 2.2.6, scipy 1.15.3 and scikit-learn 1.6.1 have no
wheel for 3.14 yet, so the pip step fails there.

Container build:

```bash
docker build -t fraud-api .
docker run -p 5001:5001 fraud-api
```

## Roadmap

None of this is built yet. Listed so the direction is on the record.

**Buyer-seller behaviour pipeline.** The model only sees one transaction at a
time plus per-location aggregates. The next version would add behaviour features:
transaction frequency for a given buyer-seller pair and how sharply it jumps,
amount relative to that pair's median, unusual hours for that pair, seller and
buyer counts per period, account age, time since the previous transaction. The
data for that does not exist in `fraudTrain.csv` / `fraudTest.csv`, so the work
starts with building and versioning those aggregates. In the code that means new
columns in `features/feature_builder.py` (the order of `FEATURE_COLUMNS` is
pinned by a test), optional fields in `schemas/request_schema.py`, then
`scripts/train.py` and `scripts/eval_model.py` as usual. Serving needs a path for
when an aggregate is unavailable; the existing pattern (leave it NaN, let the
trained imputer fill it) already covers that.

**Further fine-tuning.** Hyperparameter search on the VotingClassifier with
cross-validation kept separate from the test split, re-checking the ensemble
weights `[0.3, 0.3, 0.4]` instead of inheriting them from the notebook. After any
retrain the isotonic calibrator has to be refitted and the calibration table and
cost curve recomputed, then the thresholds re-picked from the new table. Compare
the new `models/metrics.json` against the old one rather than replacing it
quietly.

**Testing on a sandbox VM or on Kubernetes.** Today it runs as `python app.py` on
a laptop, plus CI on the GitHub runner. Next step is a clean VM (multipass,
VirtualBox or a cloud instance): clone, install, run the API, drive locust from
another machine and look at the JSON logs and `/metrics` there. After that,
minikube or k3s with a `Deployment` and `Service` from the existing Dockerfile,
liveness and readiness probes on `/health` (with a start-period, loading the
model takes a few seconds), resource requests for the 19 MB model plus pandas and
scikit-learn in memory, `FRAUD_API_KEY` from a `Secret` instead of a baked `.env`,
Prometheus scraping `/metrics`, and autoscaling only once the per-pod nature of
the in-memory counters is accounted for. Manifests would live under `k8s/`.
