"""FastAPI prediction service for MP199 (Village Milk Collection, Kochi)."""

import time

import joblib
import pandas as pd
import yaml
from fastapi import FastAPI
from fastapi.responses import RedirectResponse
from pydantic import BaseModel, ConfigDict, Field

from src.milk.clean import FEATURES, clean_breed_mix
from src.milk.json_logging import get_logger

with open("params.yaml") as f:
    PARAMS = yaml.safe_load(f)

MODEL_PATH = PARAMS["serve"]["model_path"]
model = joblib.load(MODEL_PATH)
logger = get_logger()

app = FastAPI(
    title="MP199 milk collection API",
    version="1.0",
    description=(
        "Kochi District Dairy Cooperative: predicts tomorrow's milk collection "
        "(`litres_per_day`) at a village centre, so the right truck can be booked.\n\n"
        "Client rules (bad requests get **422**): `cows` must be at least 5, "
        "`feed_kg` must be at most 5500."
    ),
)


class MilkRequest(BaseModel):
    # exactly these 8 fields; anything extra is rejected with 422
    model_config = ConfigDict(extra="forbid")

    # client rule 2: cows below 5 is always a typing mistake
    cows: int = Field(..., ge=5, description="Cows registered at the centre (min 5)",
                      examples=[120])
    buffaloes: int = Field(..., ge=0, description="Buffaloes registered", examples=[60])
    fodder_price_rs: float = Field(..., description="Green fodder price, rupees per kg",
                                   examples=[22.5])
    temp_c: float = Field(..., description="Maximum temperature, deg C", examples=[31.0])
    vet_visits: int = Field(..., ge=0, description="Vet visits this month", examples=[3])
    # client rule 1: feed_kg above 5500 is impossible
    feed_kg: float = Field(..., le=5500, description="Cattle feed sold, kg (max 5500)",
                           examples=[1800])
    breed_mix: str = Field(..., description="Main breed: desi, crossbred or mixed",
                           examples=["desi"])
    village_cluster: str = Field(..., description="Cluster A, Cluster B or Cluster C",
                                 examples=["Cluster B"])


class MilkResponse(BaseModel):
    prediction: float = Field(..., description="Predicted milk collected, litres")
    unit: str = "litres_per_day"


@app.get("/", include_in_schema=False)
def root():
    # opening http://localhost:8000 goes straight to the docs page
    return RedirectResponse(url="/docs")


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
