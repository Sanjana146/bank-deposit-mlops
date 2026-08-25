"""
FastAPI inference service for the Bank Term-Deposit model.
Run locally:   uvicorn app:app --host 0.0.0.0 --port 8000
Docs UI:       http://<host>:8000/docs
"""

import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field

app = FastAPI(title="Bank Term-Deposit Prediction API",
              description="Predicts whether a client will subscribe "
                          "to a term deposit.",
              version="1.0")

model = joblib.load("model.joblib")


class ClientData(BaseModel):
    """Raw client record — same fields as the training CSV
    (duration is excluded: it is unknown before the call)."""
    age: int = Field(..., example=41)
    job: str = Field(..., example="technician")
    marital: str = Field(..., example="married")
    education: str = Field(..., example="university.degree")
    default: str = Field(..., example="no")
    housing: str = Field(..., example="yes")
    loan: str = Field(..., example="no")
    contact: str = Field(..., example="cellular")
    month: str = Field(..., example="may")
    day_of_week: str = Field(..., example="thu")
    campaign: int = Field(..., example=2)
    pdays: int = Field(999, example=999,
                       description="999 = never contacted before")
    previous: int = Field(0, example=0)
    poutcome: str = Field("nonexistent", example="nonexistent")
    emp_var_rate: float = Field(..., alias="emp.var.rate", example=1.1)
    cons_price_idx: float = Field(..., alias="cons.price.idx", example=93.994)
    cons_conf_idx: float = Field(..., alias="cons.conf.idx", example=-36.4)
    euribor3m: float = Field(..., example=4.857)
    nr_employed: float = Field(..., alias="nr.employed", example=5191.0)

    class Config:
        populate_by_name = True


def to_frame(client: ClientData) -> pd.DataFrame:
    d = client.dict(by_alias=True)
    # Same feature engineering as in training
    d["previously_contacted"] = int(d.pop("pdays") != 999)
    return pd.DataFrame([d])


@app.get("/")
def health():
    return {"status": "ok", "model": "bank term-deposit classifier"}


@app.post("/predict")
def predict(client: ClientData):
    X = to_frame(client)
    proba = float(model.predict_proba(X)[0, 1])
    return {
        "subscription_probability": round(proba, 4),
        "prediction": "yes" if proba >= 0.5 else "no",
        "recommend_contact": bool(proba >= 0.20),  # top-scoring tier
    }
