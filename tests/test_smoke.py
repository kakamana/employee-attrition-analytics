from fastapi.testclient import TestClient

from api.main import app

client = TestClient(app)


def test_health():
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok"}


SAMPLE = dict(
    emp_id=1, age=33, tenure_yrs=4.0, dept="Sales", role_level=2,
    monthly_income=12000, overtime_pct=18.0, satisfaction_1_5=2,
    training_hrs_yr=22.0, distance_km=18.0, manager_change_count=2,
)


def test_predict_stub():
    r = client.post("/predict", json=SAMPLE)
    assert r.status_code == 200
    body = r.json()
    assert 0 <= body["attrition_prob_12m"] <= 1
    assert body["top_risk_factors"]
    assert "disclaimer" in body


def test_simulate_policy_stub():
    payload = dict(overtime_cap_pct=15.0, pay_lift_pct=5.0)
    r = client.post("/simulate_policy", json=payload)
    assert r.status_code == 200
    body = r.json()
    assert "employees_at_risk_before" in body
    assert "shap_drivers" in body
    assert isinstance(body["shap_drivers"], list)


def test_data_generator_deterministic():
    from attrition_analytics.data import generate_workforce
    a = generate_workforce(n=200, seed=42)
    b = generate_workforce(n=200, seed=42)
    assert (a == b).all().all()
