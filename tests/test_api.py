from app import app


def test_health():
    client = app.test_client()
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json["model_loaded"] is True


def test_predict():
    client = app.test_client()
    response = client.post("/predict", json={"location": 1, "amount": 250.0})
    assert response.status_code == 200
    body = response.json
    assert 0.0 <= body["fraud_probability"] <= 1.0
    assert body["decision"] in {"ALLOW", "REVIEW", "BLOCK"}


def test_predict_rejects_missing_amount():
    client = app.test_client()
    response = client.post("/predict", json={"location": 1})
    assert response.status_code == 422
