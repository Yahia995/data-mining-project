"""FastAPI application for Arabic Emotion Detection (DT-10, DT-13, DT-40, DT-41, Phase 7)."""

from __future__ import annotations

import io
import os
from collections import Counter
from contextlib import asynccontextmanager
from typing import Optional

import pandas as pd
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import Response

from api.schemas import AnalyzeRequest, AnalyzeResponse, PredictionRequest, PredictionResponse
from src.serving.predictor import BasePredictor, load_predictor

MAX_BATCH_CSV_ROWS = 1000

_predictor: Optional[BasePredictor] = None


def get_predictor() -> BasePredictor:
    global _predictor
    if _predictor is None:
        model_type = os.environ.get("PREDICTOR_TYPE", "transformer")
        _predictor = load_predictor(model_type)
    return _predictor


@asynccontextmanager
async def lifespan(app: FastAPI):
    get_predictor()
    yield


app = FastAPI(
    title="Arabic Emotion Detection API",
    description="Predicts Ekman emotions in Algerian Darija text using the trained ML pipeline.",
    version="2.0.0",
    lifespan=lifespan,
)


def _to_prediction_response(result: dict, model_type: str) -> PredictionResponse:
    """Populate model_type and top_3_emotions consistently across endpoints."""
    enriched = dict(result)
    enriched["model_type"] = model_type
    probs = enriched.get("probabilities", {})
    top_3 = sorted(probs.items(), key=lambda x: x[1], reverse=True)[:3]
    enriched["top_3_emotions"] = [{"emotion": k, "probability": round(v, 4)} for k, v in top_3]
    return PredictionResponse(**enriched)


@app.get("/")
def root() -> dict:
    """Root endpoint providing API metadata and available routes."""
    return {
        "name": "Arabic Emotion Detection API",
        "version": "2.0.0",
        "docs": "/docs",
        "health": "/health",
        "endpoints": ["GET /", "GET /health", "POST /predict", "POST /predict/batch", "POST /analyze"],
    }


@app.get("/health")
def health() -> dict:
    """Health check endpoint."""
    predictor = get_predictor()
    return {
        "status": "ok",
        "model_loaded": predictor is not None and predictor.available,
        "classes": predictor.classes_,
        "model_type": predictor.model_type,
    }


@app.post("/predict", response_model=PredictionResponse)
def predict(request: PredictionRequest) -> PredictionResponse:
    """Predict emotion and confidence scores for a single Arabic/Darija text."""
    predictor = get_predictor()
    result = predictor.predict_with_details(request.text)
    return _to_prediction_response(result, predictor.model_type)


@app.post("/predict/batch")
async def predict_batch_csv(file: UploadFile = File(...)) -> Response:
    """Accept a CSV file with a 'text' column (max 1,000 rows) and return predictions as CSV."""
    raw_bytes = await file.read()
    if not raw_bytes.strip():
        raise HTTPException(status_code=422, detail="Uploaded CSV file is empty.")

    try:
        df = pd.read_csv(io.BytesIO(raw_bytes))
    except Exception as exc:
        raise HTTPException(status_code=422, detail=f"Invalid CSV file: {exc}") from exc

    if "text" not in df.columns:
        raise HTTPException(status_code=422, detail="CSV must contain a 'text' column.")

    texts = [str(t).strip() for t in df["text"].fillna("").tolist() if str(t).strip()]
    if not texts:
        raise HTTPException(status_code=422, detail="No non-empty text rows found in CSV.")
    if len(texts) > MAX_BATCH_CSV_ROWS:
        raise HTTPException(
            status_code=422,
            detail=f"Maximum {MAX_BATCH_CSV_ROWS} rows supported per batch CSV upload.",
        )

    predictor = get_predictor()
    results = predictor.predict_batch(texts)
    out_df = pd.DataFrame(
        [
            {
                "text": r["text"],
                "emotion": r["emotion"],
                "confidence": r["confidence"],
                "uncertain": r["uncertain"],
            }
            for r in results
        ]
    )
    csv_payload = out_df.to_csv(index=False)
    return Response(
        content=csv_payload,
        media_type="text/csv; charset=utf-8",
        headers={"Content-Disposition": 'attachment; filename="predictions.csv"'},
    )


@app.post("/analyze", response_model=AnalyzeResponse)
def analyze(request: AnalyzeRequest) -> AnalyzeResponse:
    """Analyze a batch of up to 100 texts and return emotion distribution."""
    if len(request.texts) > 100:
        raise HTTPException(status_code=422, detail="Maximum 100 texts per batch request.")

    predictor = get_predictor()
    non_empty = [t for t in request.texts if t and t.strip()]
    results = predictor.predict_batch(non_empty)
    preds = [_to_prediction_response(r, predictor.model_type) for r in results]
    dist = dict(Counter(p.emotion for p in preds))
    return AnalyzeResponse(total=len(preds), predictions=preds, distribution=dist)
