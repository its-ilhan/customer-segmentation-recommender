"""FastAPI service for the customer segmentation + recommendation project.

Run it with:   uvicorn api:app --reload
Then open:     http://127.0.0.1:8000/docs
"""
import json

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

import recommender as rec

# ---------------------------------------------------------------------------
# 1. Load everything once, when the server starts
# ---------------------------------------------------------------------------
kmeans = joblib.load("kmeans_model.pkl")
scaler = joblib.load("scaler.pkl")

with open("cluster_names.json") as f:
    cluster_names = {int(k): v for k, v in json.load(f).items()}

customers = pd.read_csv("customers.csv")
products = pd.read_csv("products.csv")
profiles = rec.segment_profiles(customers)

# the 7 features, in the same order the scaler and model were trained on
FEATURES = ["Age", "Income", "Total_Spending", "NumWebPurchases",
            "NumStorePurchases", "NumWebVisitsMonth", "Recency"]

app = FastAPI(
    title="Customer Segmentation & Recommendation API",
    description="Finds a customer's segment with K-Means and recommends 3 products.",
    version="1.0.0",
)


# ---------------------------------------------------------------------------
# 2. The shape of the data a caller must send to /predict
# ---------------------------------------------------------------------------
class CustomerFeatures(BaseModel):
    Age: int = Field(..., ge=18, le=100, examples=[45])
    Income: float = Field(..., ge=0, examples=[65000])
    Total_Spending: float = Field(..., ge=0, examples=[900])
    NumWebPurchases: int = Field(..., ge=0, examples=[6])
    NumStorePurchases: int = Field(..., ge=0, examples=[7])
    NumWebVisitsMonth: int = Field(..., ge=0, examples=[5])
    Recency: int = Field(..., ge=0, examples=[30])


# ---------------------------------------------------------------------------
# 3. Helpers
# ---------------------------------------------------------------------------
def find_customer(customer_id: int) -> pd.Series:
    """Return one customer's row, or a 404 error if the ID doesn't exist."""
    match = customers[customers["ID"] == customer_id]
    if match.empty:
        raise HTTPException(status_code=404, detail=f"Customer {customer_id} not found")
    return match.iloc[0]


def recommendations_for(customer: pd.Series) -> dict:
    """One customer's details plus their 3 products, as plain JSON-ready values."""
    picks = rec.recommend(customer, products, profiles)
    return {
        "customer_id": int(customer["ID"]),
        "first_name": customer["first_name"],
        "last_name": customer["last_name"],
        "email": customer["email"],
        "segment": customer["Segment"],
        "recommendations": [
            {
                "rank": rank,
                "product_id": p["product_id"],
                "name": p["name"],
                "category": p["category"],
                "tier": p["tier"],
                "price": float(p["price"]),
                "on_sale": bool(p["on_deal"]),
                "reason": p["reason"],
            }
            for rank, (_, p) in enumerate(picks.iterrows(), start=1)
        ],
    }


# ---------------------------------------------------------------------------
# 4. Endpoints
# ---------------------------------------------------------------------------
@app.get("/")
def home():
    return {"message": "API is running. Open /docs to try it."}


@app.get("/health")
def health():
    return {"status": "ok", "customers": len(customers), "products": len(products)}


@app.get("/segments")
def segments():
    counts = customers["Segment"].value_counts()
    return [
        {"cluster": c, "segment": name, "customers": int(counts.get(name, 0))}
        for c, name in cluster_names.items()
    ]


@app.get("/customers")
def list_customers(segment: str | None = None, limit: int = 20):
    data = customers
    if segment:
        data = data[data["Segment"] == segment]
    cols = ["ID", "first_name", "last_name", "email", "Segment"]
    return data[cols].head(limit).to_dict(orient="records")


@app.get("/recommend/{customer_id}")
def recommend(customer_id: int):
    return recommendations_for(find_customer(customer_id))


@app.get("/campaign")
def campaign(segment: str | None = None, limit: int = 5):
    """Everything n8n needs for one email run: customers plus their 3 picks."""
    data = customers
    if segment:
        data = data[data["Segment"] == segment]
    return [recommendations_for(c) for _, c in data.head(limit).iterrows()]


@app.post("/predict")
def predict(features: CustomerFeatures):
    row = pd.DataFrame([features.model_dump()])[FEATURES]
    cluster = int(kmeans.predict(scaler.transform(row))[0])
    return {"cluster": cluster, "segment": cluster_names[cluster]}
