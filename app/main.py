"""FastAPI prediction service for MP199 (Village Milk Collection, Kochi)."""

import time

import joblib
import pandas as pd
import yaml
from fastapi import FastAPI
from pydantic import BaseModel, ConfigDict, Field

from src.milk.clean import FEATURES, clean_breed_mix
from src.milk.json_logging import get_logger

with open("params.yaml") as f:
    PARAMS = yaml.safe_load(f)

MODEL_PATH = PARAMS["serve"]["model_path"]
model = joblib.load(MODEL_PATH)
logger = get_logger()

app = FastAPI(title="MP199 milk collection API", version="1.0")


class MilkRequest(BaseModel):
    # exactly these 8 fields; anything extra is rejected with 422
    model_config = ConfigDict(extra="forbid")

    # client rule 2: cows below 5 is always a typing mistake
    cows: int = Field(..., ge=5)
    buffaloes: int = Field(..., ge=0)
    fodder_price_rs: float
    temp_c: float
    vet_visits: int = Field(..., ge=0)
    # client rule 1: feed_kg above 5500 is impossible
    feed_kg: float = Field(..., le=5500)
    breed_mix: str
    village_cluster: str


class MilkResponse(BaseModel):
    prediction: float
    unit: str = "litres_per_day"


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": model is not None}


@app.post("/predict", response_model=MilkResponse)
def predict(req: MilkRequest):
    start = time.perf_counter()
    row = pd.DataFrame([req.model_dump()])
    # same spelling clean-up as training (" Desi", "mix." -> desi, mixed)
    row["breed_mix"] = clean_breed_mix(row["breed_mix"])
    prediction = float(model.predict(row[FEATURES])[0])
    latency_ms = round((time.perf_counter() - start) * 1000, 2)

    # no personal data in this request, so it is safe to log the inputs
    logger.info(
        "prediction",
        extra={"fields": {**req.model_dump(), "prediction": round(prediction, 2),
                          "latency_ms": latency_ms}},
    )
    return MilkResponse(prediction=prediction)
