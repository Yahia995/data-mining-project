"""FastAPI application for Arabic Emotion Detection (DT-10, DT-13, DT-40, DT-41)."""

from __future__ import annotations

from collections import Counter
from contextlib import asynccontextmanager
from typing import Optional

from fastapi import FastAPI, HTTPException

from api.schemas import AnalyzeRequest, AnalyzeResponse, PredictionRequest, PredictionResponse
from src.mining.predict import EmotionPredictor

_predictor: Optional[EmotionPredictor] = None


def get_predictor() -> EmotionPredictor:
    global _predictor
    if _predictor is None:
        _predictor = EmotionPredictor()
    return _predictor


@asynccontextmanager
async def lifespan(app: FastAPI):
    get_predictor()
    yield


app = FastAPI(
    title="Arabic Emotion Detection API",
    description="Predicts Ekman emotions in Algerian Darija text using the trained ML pipeline.",
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/health")
def health() -> dict:
    """Health check endpoint."""
    predictor = get_predictor()
    return {"status": "ok", "model_loaded": predictor is not None, "classes": predictor.classes_}


@app.post("/predict", response_model=PredictionResponse)
def predict(request: PredictionRequest) -> PredictionResponse:
    """Predict emotion and confidence scores for a single Arabic/Darija text."""
    predictor = get_predictor()
    result = predictor.predict_with_details(request.text)
    return PredictionResponse(**result)


@app.post("/analyze", response_model=AnalyzeResponse)
def analyze(request: AnalyzeRequest) -> AnalyzeResponse:
    """Analyze a batch of up to 100 texts and return emotion distribution."""
    if len(request.texts) > 100:
        raise HTTPException(status_code=422, detail="Maximum 100 texts per batch request.")

    predictor = get_predictor()
    non_empty = [t for t in request.texts if t and t.strip()]
    results = predictor.predict_batch(non_empty)
    preds = [PredictionResponse(**r) for r in results]
    dist = dict(Counter(p.emotion for p in preds))
    return AnalyzeResponse(total=len(preds), predictions=preds, distribution=dist)
