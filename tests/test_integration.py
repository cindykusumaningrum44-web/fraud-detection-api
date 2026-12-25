import subprocess
import sys
import time
import requests
import os
import pytest


def start_server(port):
    env = os.environ.copy()
    env["PORT"] = str(port)
    # Start server as a subprocess using the same Python interpreter
    proc = subprocess.Popen(
        [sys.executable, "app.py"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env=env,
    )
    return proc


PAYLOAD = {"location": 1, "amount": 250.0}


def wait_until_up(url, timeout=40.0):
    start = time.time()
    health = url.replace("/predict", "/health")
    while True:
        try:
            requests.get(health, timeout=1.0)
            return True
        except Exception:
            if time.time() - start > timeout:
                return False
            time.sleep(0.2)


@pytest.mark.integration
def test_predict_integration():
    port = 5001
    url = f"http://127.0.0.1:{port}/predict"
    proc = start_server(port)
    try:
        assert wait_until_up(url), "Server did not start in time"
        resp = requests.post(url, json=PAYLOAD)
        assert resp.status_code == 200, resp.text
        j = resp.json()
        assert 0.0 <= j["fraud_probability"] <= 1.0
        assert j["decision"] in {"ALLOW", "REVIEW", "BLOCK"}
        assert "latency_ms" in j
        # the explanation comes back with the response
        assert isinstance(j.get("top_factors"), list)
        for f in j["top_factors"]:
            assert {"feature", "contribution", "share", "direction"} <= set(f)
    finally:
        proc.terminate()
        proc.wait(timeout=5)
