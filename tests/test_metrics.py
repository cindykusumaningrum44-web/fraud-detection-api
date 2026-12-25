from app import app


def test_metrics_exposes_counters():
    client = app.test_client()
    client.post("/predict", json={"location": 1, "amount": 250.0})

    response = client.get("/metrics")
    assert response.status_code == 200
    text = response.get_data(as_text=True)
    assert "fraud_predictions_total" in text
    assert "fraud_request_duration_seconds_bucket" in text
    assert "fraud_model_loaded 1" in text


def test_metrics_counts_rejected_requests():
    client = app.test_client()
    client.post("/predict", json={"location": 1})

    text = client.get("/metrics").get_data(as_text=True)
    assert 'fraud_requests_rejected_total{reason="invalid_schema"}' in text
