from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)

GOOD = {
    "cows": 120,
    "buffaloes": 60,
    "fodder_price_rs": 22.5,
    "temp_c": 31.0,
    "vet_visits": 3,
    "feed_kg": 1800,
    "breed_mix": "desi",
    "village_cluster": "Cluster B",
}


def test_health():
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


def test_predict_ok():
    r = client.post("/predict", json=GOOD)
    assert r.status_code == 200
    assert r.json()["prediction"] > 0


def test_feed_kg_above_5500_rejected():
    r = client.post("/predict", json={**GOOD, "feed_kg": 5501})
    assert r.status_code == 422


def test_feed_kg_5500_allowed():
    r = client.post("/predict", json={**GOOD, "feed_kg": 5500})
    assert r.status_code == 200


def test_cows_below_5_rejected():
    r = client.post("/predict", json={**GOOD, "cows": 4})
    assert r.status_code == 422


def test_cows_5_allowed():
    r = client.post("/predict", json={**GOOD, "cows": 5})
    assert r.status_code == 200


def test_missing_field_rejected():
    body = dict(GOOD)
    del body["temp_c"]
    r = client.post("/predict", json=body)
    assert r.status_code == 422


def test_extra_field_rejected():
    # the leaking column must never be accepted by the service
    r = client.post("/predict", json={**GOOD, "litres_paid_in_passbook": 500.0})
    assert r.status_code == 422


def test_root_redirects_to_docs():
    r = client.get("/", follow_redirects=False)
    assert r.status_code in (302, 307)
    assert r.headers["location"] == "/docs"
