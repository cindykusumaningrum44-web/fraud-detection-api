"""Structured logging and metrics for the Flask API.

Hand written on purpose, no prometheus_client: the Prometheus text format is
simple enough and an extra dependency only makes the image heavier.

Used by app.py:
    setup_logging()            -> every log line becomes one JSON object
    record_decision(...)       -> bump counters and the latency histogram
    record_reject(reason)      -> bump the reject counter
    render_metrics(...)        -> body of the /metrics endpoint
"""

import json
import logging
import threading
import time
from typing import Dict

# Upper bounds of the latency buckets in seconds. The last bucket is always +Inf.
BUCKETS = (0.01, 0.05, 0.1, 0.5, 1.0)

_started_at = time.time()
_lock = threading.Lock()

_decisions: Dict[str, int] = {}
_rejects: Dict[str, int] = {}
_buckets = {b: 0 for b in BUCKETS}
_latency_sum = 0.0
_latency_count = 0


class JsonFormatter(logging.Formatter):
    """One line of JSON per log record, so a collector can parse it."""

    def format(self, record: logging.LogRecord) -> str:
        payload = {
            "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(record.created)),
            "level": record.levelname,
            "logger": record.name,
            "msg": record.getMessage(),
        }
        # extra fields come from logger.info("...", extra={"fields": {...}})
        for key, value in getattr(record, "fields", {}).items():
            payload[key] = value
        return json.dumps(payload, default=str)


def setup_logging(level: int = logging.INFO) -> None:
    handler = logging.StreamHandler()
    handler.setFormatter(JsonFormatter())

    root = logging.getLogger()
    if root.handlers:
        root.handlers.clear()
    root.addHandler(handler)
    root.setLevel(level)


def log_event(event: str, **fields) -> None:
    logging.getLogger("fraud").info(event, extra={"fields": fields})


def record_decision(decision: str, latency_ms: float) -> None:
    global _latency_sum, _latency_count

    seconds = latency_ms / 1000.0
    with _lock:
        _decisions[decision] = _decisions.get(decision, 0) + 1
        _latency_sum += seconds
        _latency_count += 1
        for bound in BUCKETS:
            if seconds <= bound:
                _buckets[bound] += 1


def record_reject(reason: str) -> None:
    with _lock:
        _rejects[reason] = _rejects.get(reason, 0) + 1


def render_metrics(model_loaded: bool) -> str:
    lines = []

    lines.append("# HELP fraud_predictions_total Predictions per decision")
    lines.append("# TYPE fraud_predictions_total counter")
    with _lock:
        for decision, count in sorted(_decisions.items()):
            lines.append(f'fraud_predictions_total{{decision="{decision}"}} {count}')
        if not _decisions:
            lines.append("# no predictions yet")

    lines.append("# HELP fraud_requests_rejected_total Requests rejected before reaching the model")
    lines.append("# TYPE fraud_requests_rejected_total counter")
    with _lock:
        for reason, count in sorted(_rejects.items()):
            lines.append(f'fraud_requests_rejected_total{{reason="{reason}"}} {count}')

    lines.append("# HELP fraud_request_duration_seconds Time spent handling /predict")
    lines.append("# TYPE fraud_request_duration_seconds histogram")
    with _lock:
        # buckets are counted cumulatively (value <= bound), as Prometheus expects
        for bound in BUCKETS:
            lines.append(f'fraud_request_duration_seconds_bucket{{le="{bound}"}} {_buckets[bound]}')
        lines.append(f'fraud_request_duration_seconds_bucket{{le="+Inf"}} {_latency_count}')
        lines.append(f"fraud_request_duration_seconds_count {_latency_count}")
        lines.append(f"fraud_request_duration_seconds_sum {_latency_sum:.6f}")

    lines.append("# HELP fraud_model_loaded 1 when the model was loaded successfully")
    lines.append("# TYPE fraud_model_loaded gauge")
    lines.append(f"fraud_model_loaded {1 if model_loaded else 0}")

    lines.append("# HELP fraud_uptime_seconds Seconds since the process started")
    lines.append("# TYPE fraud_uptime_seconds gauge")
    lines.append(f"fraud_uptime_seconds {time.time() - _started_at:.1f}")

    return "\n".join(lines) + "\n"
