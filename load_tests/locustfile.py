"""Load test for POST /predict and GET /health.

Interactive:
    locust -f load_tests/locustfile.py --host http://127.0.0.1:5001

Headless, which is what the numbers in README come from:
    locust -f load_tests/locustfile.py --host http://127.0.0.1:5001 \
        --headless -u 20 -r 5 -t 60s
"""

import random

from locust import HttpUser, between, task

# Only the fields the schema actually accepts. Everything else (derived ratios,
# per-location aggregates) is filled in by features/feature_builder.py.
BASE_TRANSACTION = {
    "location": "New York",
    "transaction_type": "online",
    "transaction_category": "retail",
    "day_of_week": 2,
    "customer_city_population": 0,
    "customer_no_transactions": 0,
    "customer_no_orders": 0,
    "customer_no_payments": 0,
    "merchant_name": "TestA",
}


class PredictUser(HttpUser):
    wait_time = between(1, 3)

    @task(10)
    def predict(self):
        payload = dict(BASE_TRANSACTION)
        payload["amount"] = round(random.uniform(5, 800), 2)
        payload["hour_of_day"] = random.randint(0, 23)
        self.client.post("/predict", json=payload, name="POST /predict")

    @task(1)
    def health(self):
        # used to be GET /, which no longer exists on app.py and returned 404
        self.client.get("/health", name="GET /health")
