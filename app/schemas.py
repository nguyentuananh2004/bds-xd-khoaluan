"""Pydantic request/response schemas."""

from typing import Dict, Optional
from pydantic import BaseModel, Field


class WhatIfRequest(BaseModel):
    ticker: str = Field(..., min_length=2, max_length=10)
    title: str = Field(..., min_length=3, max_length=500)
    date: Optional[str] = None


class DirectPredictRequest(BaseModel):
    features: Dict[str, float]
