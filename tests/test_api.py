"""Integration tests for FastAPI endpoints, validation, and authentication."""
import io
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from api import app


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as test_client:
        yield test_client


def test_root_redirect(client):
    """Verifies that the root path redirects to /docs."""
    response = client.get("/", follow_redirects=False)
    assert response.status_code in [307, 308]
    assert response.headers["location"] == "/docs"


def test_health_endpoint(client):
    """Verifies that the /health endpoint reports healthy system status."""
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "healthy"
    assert data["models_loaded"] is True
    assert data["feature_count"] >= 30


def test_model_info_endpoint(client):
    """Verifies that the /models/info endpoint returns architecture metadata."""
    response = client.get("/models/info")
    assert response.status_code == 200
    data = response.json()
    assert data["ensemble_type"] == "Hybrid 2-Stage Stacking"
    assert "1D-CNN" in data["base_learners"]
    assert "Bi-LSTM" in data["base_learners"]
    assert len(data["feature_names"]) >= 30
    assert len(data["raw_input_features"]) == 30


def test_predict_single_endpoint(client):
    """Verifies real-time single transaction scoring and two-level SHAP output."""
    payload = {
        "Time": 406.0,
        "Amount": 149.50,
        "features": {
            "V1": -2.31,
            "V2": 1.95,
            "V14": -4.28
        }
    }
    response = client.post("/predict?threshold=0.50&explain=true", json=payload)
    assert response.status_code == 200
    data = response.json()

    assert "is_fraud" in data
    assert 0.0 <= data["ensemble_probability"] <= 1.0
    assert "risk_tier" in data
    assert "base_learners" in data
    assert data["processing_time_ms"] > 0.0
    assert "explanation" in data
    assert "model_contributions" in data["explanation"]
    assert len(data["explanation"]["model_contributions"]) == 4
    assert "risk_drivers" in data["explanation"]


def test_predict_validation_rejects_negative_amount(client):
    """Verifies Pydantic rejects negative Amount or Time values."""
    bad_payload = {"Time": 10.0, "Amount": -50.0}
    response = client.post("/predict", json=bad_payload)
    assert response.status_code == 422


def test_predict_batch_endpoint(client):
    """Verifies batch scoring across multiple transactions."""
    payload = {
        "threshold": 0.50,
        "transactions": [
            {"Time": 100.0, "Amount": 15.0, "features": {"V1": 0.5}},
            {"Time": 200.0, "Amount": 550.0, "features": {"V1": -3.2, "V14": -5.1}},
        ]
    }
    response = client.post("/predict/batch", json=payload)
    assert response.status_code == 200
    data = response.json()

    assert data["total_audited"] == 2
    assert "flagged_frauds" in data
    assert len(data["results"]) == 2


def test_upload_csv_endpoint(client):
    """Verifies /predict/upload-csv scores valid CSVs and rejects missing columns."""
    raw_cols = ["Time"] + [f"V{i}" for i in range(1, 29)] + ["Amount"]
    df = pd.DataFrame([
        {c: 100.0 if c in ("Time", "Amount") else 0.1 for c in raw_cols},
        {c: 400.0 if c in ("Time", "Amount") else -2.5 for c in raw_cols},
    ])
    csv_buf = io.BytesIO(df.to_csv(index=False).encode("utf-8"))

    res = client.post(
        "/predict/upload-csv?threshold=0.50&include_rows=true",
        files={"file": ("sample.csv", csv_buf, "text/csv")},
    )
    assert res.status_code == 200
    data = res.json()
    assert data["rows_scored"] == 2
    assert len(data["rows"]) == 2

    # Missing required columns returns 400
    bad_df = pd.DataFrame([{"Time": 10.0, "Amount": 5.0}])
    bad_buf = io.BytesIO(bad_df.to_csv(index=False).encode("utf-8"))
    bad_res = client.post(
        "/predict/upload-csv",
        files={"file": ("bad.csv", bad_buf, "text/csv")},
    )
    assert bad_res.status_code == 400


def test_optional_api_key_auth(client, monkeypatch):
    """Verifies X-API-Key enforcement when API_KEY environment variable is set."""
    monkeypatch.setenv("API_KEY", "test-secret-key")
    payload = {"Time": 100.0, "Amount": 20.0}

    unauth = client.post("/predict", json=payload)
    assert unauth.status_code == 401

    wrong = client.post("/predict", json=payload, headers={"X-API-Key": "wrong"})
    assert wrong.status_code == 401

    ok = client.post("/predict", json=payload, headers={"X-API-Key": "test-secret-key"})
    assert ok.status_code == 200

    # /health stays open for container readiness probes
    assert client.get("/health").status_code == 200
