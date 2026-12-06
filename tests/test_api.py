import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fastapi.testclient import TestClient
from src.api import app
from src.config import ROOT
import pandas as pd

client = TestClient(app)


def sample_payload():
    df = pd.read_csv(ROOT / "data/raw/Dataset.csv").head(1)
    row = df.drop(columns=["FraudFound_P", "RepNumber"]).iloc[0].to_dict()
    row["PolicyNumber"] = int(row["PolicyNumber"])
    for key, value in list(row.items()):
        if hasattr(value, "item"):
            row[key] = value.item()
    return row


def test_health_endpoint():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_predict_valid_claim():
    response = client.post("/predict", json=sample_payload())
    assert response.status_code == 200
    body = response.json()
    assert 0 <= body["fraud_risk_score"] <= 1
    assert body["model_version"]


def test_predict_rejects_invalid_age():
    payload = sample_payload()
    payload["Age"] = 150
    response = client.post("/predict", json=payload)
    assert response.status_code == 422


def test_metrics_endpoint():
    response = client.get("/metrics")
    assert response.status_code == 200
