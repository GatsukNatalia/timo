from __future__ import annotations
import time
import statistics
from fastapi.testclient import TestClient
from src.api import app
from tests.test_api import sample_payload

client = TestClient(app)
latencies = []
payload = sample_payload()
for _ in range(100):
    start = time.perf_counter()
    response = client.post("/predict", json=payload)
    latencies.append(time.perf_counter() - start)
    assert response.status_code == 200, response.text
latencies_sorted = sorted(latencies)
p95 = latencies_sorted[int(0.95 * (len(latencies_sorted) - 1))]
print({
    "requests": len(latencies),
    "mean_ms": round(statistics.mean(latencies) * 1000, 2),
    "p95_ms": round(p95 * 1000, 2),
    "max_ms": round(max(latencies) * 1000, 2),
})
