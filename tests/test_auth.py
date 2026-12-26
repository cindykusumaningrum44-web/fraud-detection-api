import app as app_module
from app import app


def test_open_when_no_key_is_configured(monkeypatch):
    monkeypatch.setattr(app_module, "API_KEY", None)
    client = app.test_client()
    response = client.post("/predict", json={"location": 1, "amount": 250.0})
    assert response.status_code == 200


def test_rejects_missing_key_when_configured(monkeypatch):
    monkeypatch.setattr(app_module, "API_KEY", "rahasia")
    client = app.test_client()
    response = client.post("/predict", json={"location": 1, "amount": 250.0})
    assert response.status_code == 401


def test_accepts_the_right_key(monkeypatch):
    monkeypatch.setattr(app_module, "API_KEY", "rahasia")
    client = app.test_client()
    response = client.post(
        "/predict",
        json={"location": 1, "amount": 250.0},
        headers={"X-API-KEY": "rahasia"},
    )
    assert response.status_code == 200


def test_health_is_public_even_with_a_key(monkeypatch):
    monkeypatch.setattr(app_module, "API_KEY", "rahasia")
    client = app.test_client()
    assert client.get("/health").status_code == 200
