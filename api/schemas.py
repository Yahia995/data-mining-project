"""Pydantic request and response schemas for the FastAPI endpoints (DT-10, DT-13, DT-40, DT-41, Phase 7)."""

from __future__ import annotations

from typing import Dict, List, Optional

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


class Top3Emotion(BaseModel):
    emotion: str = Field(..., description="Emotion label")
    probability: float = Field(..., description="Probability score")


class PredictionResponse(BaseModel):
    text: str
    emotion: str
    confidence: float
    uncertain: bool = Field(default=False, description="True when confidence < 0.5")
    probabilities: Dict[str, float]
    top_3_emotions: List[Top3Emotion] = Field(
        default_factory=list,
        description="Top-3 emotions with probabilities (new in Phase 7)",
    )
    model_type: Optional[str] = Field(
        default=None,
        description="Model family used for inference (sklearn/transformer/ensemble)",
    )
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
