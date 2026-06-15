from fastapi.testclient import TestClient

from src.api import app


def _example_payload():
    return {
        "crop_type": "maize",
        "soil_type": "loam",
        "region": "US-Midwest",
        "year": 2024,
        "rainfall_mm": 720,
        "avg_temp_c": 22.5,
        "sunlight_hours": 8.0,
        "soil_ph": 6.4,
        "soil_organic_matter": 3.5,
        "fertilizer_n": 140,
        "fertilizer_p": 50,
        "fertilizer_k": 60,
        "irrigation": 1,
        "pesticide_kg": 2.5,
        "confidence": 0.9,
    }


def test_health_and_predict():
    with TestClient(app) as client:
        assert client.get("/health").json()["status"] == "ok"

        resp = client.post("/predict", json=_example_payload())
        assert resp.status_code == 200
        body = resp.json()
        assert body["lower"] <= body["prediction"] <= body["upper"]
        assert body["unit"] == "t/ha"


def test_predict_validation_error():
    with TestClient(app) as client:
        bad = _example_payload()
        bad["soil_ph"] = 99  # out of range
        assert client.post("/predict", json=bad).status_code == 422


def test_batch_and_metrics():
    with TestClient(app) as client:
        batch = {"items": [_example_payload(), _example_payload()]}
        resp = client.post("/predict/batch", json=batch)
        assert resp.status_code == 200
        assert len(resp.json()["results"]) == 2

        metrics = client.get("/metrics").json()
        assert "metrics" in metrics and "r2" in metrics["metrics"]


def test_ab_test_endpoint():
    with TestClient(app) as client:
        payload = {
            "base": _example_payload(),
            "lever": "fertilizer_n",
            "control_value": 60,
            "treatment_value": 180,
            "n_samples": 100,
        }
        resp = client.post("/ab-test", json=payload)
        assert resp.status_code == 200
        assert "p_value" in resp.json()
