"""Pydantic request and response schemas for the FastAPI endpoints."""

from __future__ import annotations

from typing import Dict, List

from pydantic import BaseModel, Field, field_validator


class FeatureContribution(BaseModel):
    feature: str
    contribution: float


class PredictionRequest(BaseModel):
    text: str = Field(..., min_length=1, description="Arabic or Darija text to classify")

    @field_validator("text")
    @classmethod
    def text_must_not_be_blank(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("Text must not be empty or whitespace-only.")
        return v


class PredictionResponse(BaseModel):
    text: str
    emotion: str
    confidence: float
    uncertain: bool = Field(default=False, description="True when confidence < 0.5")
    probabilities: Dict[str, float]
    top_features: List[FeatureContribution] = []


class AnalyzeRequest(BaseModel):
    texts: List[str] = Field(..., min_length=1, max_length=100, description="List of texts (max 100)")

    @field_validator("texts")
    @classmethod
    def texts_must_not_be_blank(cls, v: List[str]) -> List[str]:
        cleaned = [t for t in v if t and t.strip()]
        if not cleaned:
            raise ValueError("At least one non-empty text is required.")
        return v


class AnalyzeResponse(BaseModel):
    total: int
    predictions: List[PredictionResponse]
    distribution: Dict[str, int]
