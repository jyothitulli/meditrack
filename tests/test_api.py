"""
Integration tests for MediTrack FastAPI REST API (100% Milestone).
"""
from fastapi.testclient import TestClient
from api.main import app

client = TestClient(app)


def _sample_payload(model_type: str = "calibrated"):
    return {
        "model_type": model_type,
        "hf_pk": 15,
        "productID": 17,
        "name1": "Metoclopramide HCl 10mg, Tab",
        "district": "Western Rural",
        "facility_type": "MCHP",
        "current_stock": 10.0,
        "open_balance": 50.0,
        "current_consumption": 120.0,
        "current_received": 0.0,
        "current_stockout": 1,
        "consumption_roll3_mean": 110.0,
        "consumption_roll6_mean": 100.0,
        "consumption_roll3_std": 20.0,
        "stock_change_1m": -40.0,
        "stock_to_consumption_ratio": 0.083,
        "estimated_days_of_stock": 2.7,
        "historical_stockout_rate": 0.45,
        "facility_type_encoded": 2,
        "district_encoded": 14,
        "is_rainy_season": 1,
        "sin_month": -0.5,
        "cos_month": -0.866,
        "consumption_surge_ratio": 1.2,
        "stockout_acceleration": 0.2,
    }


def test_health_and_model_info():
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert body["models_loaded"]["calibrated"] is True

    m = client.get("/model-info")
    assert m.status_code == 200
    assert m.json()["feature_count"] == 19


def test_predict_single_and_batch():
    r = client.post("/predict", json=_sample_payload("calibrated"))
    assert r.status_code == 200
    data = r.json()
    assert 0.0 <= data["stockout_probability"] <= 1.0
    assert data["risk_level"] in ["LOW", "MEDIUM", "HIGH"]
    assert data["recommended_order_qty"] >= 0

    b = client.post("/predict/batch", json={"model_type": "gbm", "items": [_sample_payload("gbm"), _sample_payload("gbm")]})
    assert b.status_code == 200
    assert b.json()["count"] == 2


def test_reorder_endpoint():
    r = client.post("/reorder", json={
        "current_stock": 20.0,
        "monthly_consumption": 300.0,
        "consumption_std": 30.0,
        "lead_time_days": 14,
        "review_period_days": 30,
    })
    assert r.status_code == 200
    body = r.json()
    assert body["recommended_order_qty"] > 400
    assert body["safety_stock"] >= 70


def test_simulate_endpoint():
    r = client.post("/simulate", json={
        "current_stock": 100.0,
        "monthly_consumption": 210.0,
        "consumption_std": 35.0,
        "horizon_days": 30,
        "incoming_order_qty": 150.0,
        "n_simulations": 250,
    })
    assert r.status_code == 200
    body = r.json()
    assert 0.0 <= body["custom_simulation"]["stockout_probability"] <= 1.0
    assert len(body["stress_scenarios"]) == 4


def test_districts_facilities_and_rebalance():
    d = client.get("/districts")
    assert d.status_code == 200
    assert d.json()["count"] == 16

    f = client.get("/facilities?district=Kenema&limit=10")
    assert f.status_code == 200
    assert f.json()["count"] <= 10

    reb = client.post("/rebalance", json={"district": "Kenema", "min_surplus_days": 45.0, "max_transfers": 10})
    assert reb.status_code == 200
    assert reb.json()["mode"] == "batch_plan"
    assert "transfers" in reb.json()


def test_alerts_generate_and_history():
    r = client.post("/alerts/generate", json={"min_severity": "CRITICAL", "max_alerts": 5})
    assert r.status_code == 200
    assert r.json()["count"] <= 5

    h = client.get("/alerts/history?limit=10")
    assert h.status_code == 200
    assert "history" in h.json()
