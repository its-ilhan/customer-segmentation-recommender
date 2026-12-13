"""Automatic tests for api.py.  Run with:  pytest -v"""
from fastapi.testclient import TestClient

from api import app

client = TestClient(app)


def test_health():
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["customers"] == 2216


def test_segments_has_six():
    assert len(client.get("/segments").json()) == 6


def test_recommend_known_customer():
    r = client.get("/recommend/5524")
    assert r.status_code == 200
    body = r.json()
    assert body["first_name"] == "Sam"
    assert len(body["recommendations"]) == 3
    assert body["recommendations"][0]["name"] == "Rioja Reserva"


def test_recommend_unknown_customer_gives_404():
    assert client.get("/recommend/999999").status_code == 404


def test_customers_filter_by_segment():
    rows = client.get("/customers", params={"segment": "Affluent Seniors", "limit": 5}).json()
    assert len(rows) == 5
    assert all(r["Segment"] == "Affluent Seniors" for r in rows)


def test_campaign_returns_picks():
    rows = client.get("/campaign", params={"limit": 3}).json()
    assert len(rows) == 3
    assert all(len(r["recommendations"]) == 3 for r in rows)


def test_predict_rich_big_spender():
    r = client.post("/predict", json={
        "Age": 45, "Income": 85000, "Total_Spending": 1500, "NumWebPurchases": 5,
        "NumStorePurchases": 9, "NumWebVisitsMonth": 2, "Recency": 40})
    assert r.status_code == 200
    assert r.json()["segment"] == "Affluent Big Spenders"


def test_predict_rejects_bad_input():
    r = client.post("/predict", json={"Age": 5, "Income": -1})
    assert r.status_code == 422
